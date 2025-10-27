import asyncio
import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
import logging
import os

from llama_index.core import VectorStoreIndex, StorageContext, Settings, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core import VectorStoreIndex

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class QueryMetrics:
    """Metrics for a single query"""
    question: str
    total_latency: float
    retrieval_time: float
    llm_time: float
    post_processing_time: float
    documents_retrieved: int
    documents_used: int
    input_tokens: int
    output_tokens: int
    estimated_cost: float


@dataclass
class SourceSnippet:
    """Source citation with snippet"""
    title: str
    url: str
    snippet: str

class RAGQueryEngine:
    """Query engine for RAG system"""
    
    def __init__(self):
        # Configure LlamaIndex settings
        Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
        Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # Connect to Qdrant (Docker or cloud)
        logger.info("Connecting to Qdrant...")
        self.qdrant_client = QdrantClient(
            url=f"http://{os.getenv('QDRANT_HOST', 'localhost')}:{os.getenv('QDRANT_PORT', '6333')}"
        )

        # Create Qdrant vector store
        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name="transfi_docs"
        )

       
        # Load index
   
        logger.info("Rebuilding index from Qdrant vector store...")
        self.index = VectorStoreIndex.from_vector_store(self.vector_store)
        
        # Build query engine
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=5,
            response_mode="compact"
        )
        
        logger.info("✅ Query engine ready and connected to Qdrant!")

    def extract_sources(self, response) -> List[SourceSnippet]:
        """Extract source citations from response"""
        sources = []
        seen_urls = set()
        
        if hasattr(response, 'source_nodes'):
            for node in response.source_nodes:
                metadata = node.node.metadata
                url = metadata.get('url', 'Unknown')
                
                # Avoid duplicate URLs
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                
                # Extract snippet (first 150 chars of the node text)
                snippet = node.node.text[:150].strip()
                if len(node.node.text) > 150:
                    snippet += "..."
                
                sources.append(SourceSnippet(
                    title=metadata.get('title', 'Untitled'),
                    url=url,
                    snippet=snippet
                ))
        
        return sources
    
    def estimate_tokens(self, text: str) -> int:
        """Rough token estimation (1 token ≈ 4 chars)"""
        return len(text) // 4
    
    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost based on GPT-4o-mini pricing"""
        # GPT-4o-mini: $0.150/1M input tokens, $0.600/1M output tokens
        input_cost = (input_tokens / 1_000_000) * 0.150
        output_cost = (output_tokens / 1_000_000) * 0.600
        return input_cost + output_cost
    
    async def query(self, question: str) -> tuple[str, List[SourceSnippet], QueryMetrics]:
        """Process a single query"""
        start_time = time.time()
        
        # Retrieval phase
        retrieval_start = time.time()
        response = await asyncio.to_thread(self.query_engine.query, question)
        retrieval_time = time.time() - retrieval_start
        
        # LLM time is part of retrieval in LlamaIndex
        llm_time = retrieval_time * 0.8  # Approximate
        retrieval_time = retrieval_time * 0.2
        
        # Post-processing
        post_start = time.time()
        sources = self.extract_sources(response)
        post_time = time.time() - post_start
        
        # Calculate metrics
        answer_text = str(response)
        input_tokens = self.estimate_tokens(question)
        output_tokens = self.estimate_tokens(answer_text)
        
        # Add context tokens from retrieved documents
        if hasattr(response, 'source_nodes'):
            for node in response.source_nodes:
                input_tokens += self.estimate_tokens(node.node.text)
        
        metrics = QueryMetrics(
            question=question,
            total_latency=time.time() - start_time,
            retrieval_time=retrieval_time,
            llm_time=llm_time,
            post_processing_time=post_time,
            documents_retrieved=len(response.source_nodes) if hasattr(response, 'source_nodes') else 0,
            documents_used=len(sources),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost=self.estimate_cost(input_tokens, output_tokens)
        )
        
        return answer_text, sources, metrics
    
    async def batch_query(self, questions: List[str]) -> List[tuple[str, List[SourceSnippet], QueryMetrics]]:
        """Process multiple queries concurrently"""
        tasks = [self.query(q) for q in questions]
        results = await asyncio.gather(*tasks)
        return results


def print_query_result(answer: str, sources: List[SourceSnippet], metrics: QueryMetrics):
    """Pretty print query results"""
    print("\n" + "="*80)
    print(f"Question: {metrics.question}")
    print("="*80)
    
    print(f"\nAnswer:\n{answer}\n")
    
    if sources:
        print("Sources:")
        for i, source in enumerate(sources, 1):
            print(f"\n{i}. {source.title} - {source.url}")
            print(f'   Snippet: "{source.snippet}"')
    
    print("\n" + "-"*80)
    print("Metrics:")
    print(f"  Total Latency: {metrics.total_latency:.2f}s")
    print(f"  Retrieval Time: {metrics.retrieval_time:.2f}s")
    print(f"  LLM Time: {metrics.llm_time:.2f}s")
    print(f"  Post-processing Time: {metrics.post_processing_time:.3f}s")
    print(f"  Documents Retrieved: {metrics.documents_retrieved}")
    print(f"  Documents Used in Answer: {metrics.documents_used}")
    print(f"  Input Tokens: {metrics.input_tokens:,}")
    print(f"  Output Tokens: {metrics.output_tokens:,}")
    print(f"  Estimated Cost: ${metrics.estimated_cost:.4f}")
    print("="*80 + "\n")


def print_batch_summary(results: List[tuple[str, List[SourceSnippet], QueryMetrics]]):
    """Print summary for batch processing"""
    total_latency = sum(m.total_latency for _, _, m in results)
    total_input_tokens = sum(m.input_tokens for _, _, m in results)
    total_output_tokens = sum(m.output_tokens for _, _, m in results)
    total_cost = sum(m.estimated_cost for _, _, m in results)
    
    print("\n" + "="*80)
    print("=== Batch Processing Summary ===")
    print("="*80)
    print(f"Total Questions: {len(results)}")
    print(f"Total Time: {total_latency:.2f}s")
    print(f"Average Time per Question: {total_latency/len(results):.2f}s")
    print(f"Total Input Tokens: {total_input_tokens:,}")
    print(f"Total Output Tokens: {total_output_tokens:,}")
    print(f"Total Estimated Cost: ${total_cost:.4f}")
    print("="*80 + "\n")


async def main():
    parser = argparse.ArgumentParser(description="Query the TransFi RAG system")
    parser.add_argument(
        '--question',
        type=str,
        help='Single question to ask'
    )
    parser.add_argument(
        '--questions',
        type=str,
        help='Path to file containing questions (one per line)'
    )
    parser.add_argument(
        '--concurrent',
        action='store_true',
        help='Process questions concurrently (only with --questions)'
    )
    args = parser.parse_args()
    
    if not args.question and not args.questions:
        parser.error("Either --question or --questions must be provided")
    
    # Initialize query engine
    try:
        engine = RAGQueryEngine()
    except FileNotFoundError as e:
        logger.error(str(e))
        return
    
    # Process queries
    if args.question:
        # Single question
        logger.info(f"Processing single question...")
        answer, sources, metrics = await engine.query(args.question)
        print_query_result(answer, sources, metrics)
        
       
        
    elif args.questions:
        # Multiple questions
        questions_file = Path(args.questions)
        if not questions_file.exists():
            logger.error(f"Questions file {args.questions} not found")
            return
        
        questions = questions_file.read_text().strip().split('\n')
        questions = [q.strip() for q in questions if q.strip()]
        
        logger.info(f"Processing {len(questions)} questions...")
        
        if args.concurrent:
            logger.info("Using concurrent processing...")
            start_time = time.time()
            results = await engine.batch_query(questions)
            logger.info(f"Completed in {time.time() - start_time:.2f}s")
        else:
            logger.info("Using sequential processing...")
            results = []
            for question in questions:
                result = await engine.query(question)
                results.append(result)
        
        # Print all results
        for answer, sources, metrics in results:
            print_query_result(answer, sources, metrics)
        
        # Print summary
        print_batch_summary(results)
        
        # Save results
        results_file = Path(args.storage) / "batch_query_results.json"
        with open(results_file, 'w') as f:
            json.dump([{
                'answer': answer,
                'sources': [asdict(s) for s in sources],
                'metrics': asdict(metrics)
            } for answer, sources, metrics in results], f, indent=2)
        
        logger.info(f"Results saved to {results_file}")


if __name__ == "__main__":
    asyncio.run(main())