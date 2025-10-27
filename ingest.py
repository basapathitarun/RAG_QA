import asyncio
import aiohttp
import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
import os

from llama_index.core import VectorStoreIndex, Document, Settings, StorageContext
from llama_index.core.node_parser import SentenceSplitter
# from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from qdrant_client import QdrantClient
from llama_index.vector_stores.qdrant import QdrantVectorStore

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PageData:
    """Structure for scraped page data"""
    title: str
    url: str
    short_description: str
    long_description: str
    raw_html: str
    scraped_at: str


@dataclass
class IngestionMetrics:
    """Metrics for ingestion process"""
    total_time: float = 0.0
    pages_scraped: int = 0
    pages_failed: int = 0
    total_chunks: int = 0
    total_tokens: int = 0
    embedding_time: float = 0.0
    indexing_time: float = 0.0
    avg_scraping_time: float = 0.0
    errors: List[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class AsyncWebScraper:
    """Async web scraper for TransFi website"""
    
    def __init__(self, base_url: str, max_concurrent: int = 5):
        self.base_url = base_url
        self.max_concurrent = max_concurrent
        self.visited_urls = set()
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.session = None
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def fetch_page(self, url: str) -> tuple[str, str]:
        """Fetch a single page"""
        async with self.semaphore:
            try:
                logger.info(f"Fetching: {url}")
                async with self.session.get(url, timeout=30) as response:
                    if response.status == 200:
                        html = await response.text()
                        return url, html
                    else:
                        logger.error(f"Failed to fetch {url}: Status {response.status}")
                        return url, None
            except Exception as e:
                logger.error(f"Error fetching {url}: {str(e)}")
                return url, None
    
    def extract_product_links(self, html: str, base_url: str) -> List[str]:
        """Extract product and solution links from HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        links = set()
        
        # Find links in navigation and main content
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(base_url, href)
            
            # Filter for products and solutions pages
            if any(keyword in full_url.lower() for keyword in ['product', 'solution', 'bizpay', 'collect', 'ramp']):
                if full_url.startswith(self.base_url):
                    links.add(full_url)
        
        return list(links)
    
    def parse_page(self, url: str, html: str) -> PageData:
        """Parse HTML and extract structured data"""
        soup = BeautifulSoup(html, 'html.parser')
        
        # Extract title
        title = soup.find('h1')
        title = title.get_text(strip=True) if title else soup.title.string if soup.title else "Untitled"
        
        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()
        
        # Extract text content
        text_content = soup.get_text(separator=' ', strip=True)
        
        # Extract short description (first paragraph or meta description)
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        short_desc = meta_desc['content'] if meta_desc and 'content' in meta_desc.attrs else ""
        
        if not short_desc:
            # Get first paragraph
            first_p = soup.find('p')
            short_desc = first_p.get_text(strip=True)[:200] if first_p else text_content[:200]
        
        # Long description is the full cleaned text
        long_desc = text_content
        
        return PageData(
            title=title,
            url=url,
            short_description=short_desc,
            long_description=long_desc,
            raw_html=html,
            scraped_at=datetime.now().isoformat()
        )
    
    async def scrape_all(self, start_url: str) -> tuple[List[PageData], List[str]]:
        """Scrape all relevant pages"""
        # First, fetch the homepage to get all links
        _, homepage_html = await self.fetch_page(start_url)
        
        if not homepage_html:
            logger.error("Failed to fetch homepage")
            return [], ["Failed to fetch homepage"]
        
        # Extract all product/solution links
        urls_to_scrape = self.extract_product_links(homepage_html, start_url)
        urls_to_scrape.append(start_url)  # Include homepage
        urls_to_scrape = list(set(urls_to_scrape))  # Remove duplicates
        
        logger.info(f"Found {len(urls_to_scrape)} URLs to scrape")
        
        # Fetch all pages concurrently
        scraping_start = time.time()
        tasks = [self.fetch_page(url) for url in urls_to_scrape]
        results = await asyncio.gather(*tasks)
        scraping_time = time.time() - scraping_start
        
        # Parse results
        pages_data = []
        errors = []
        
        for url, html in results:
            if html:
                try:
                    page_data = self.parse_page(url, html)
                    pages_data.append(page_data)
                except Exception as e:
                    error_msg = f"Error parsing {url}: {str(e)}"
                    logger.error(error_msg)
                    errors.append(error_msg)
            else:
                errors.append(f"Failed to fetch: {url}")
        
        avg_time = scraping_time / len(urls_to_scrape) if urls_to_scrape else 0
        logger.info(f"Scraped {len(pages_data)} pages in {scraping_time:.2f}s (avg: {avg_time:.2f}s per page)")
        
        return pages_data, errors


class RAGIndexer:
    """RAG indexer using LlamaIndex"""
    
    def __init__(self):
        
        # Configure LlamaIndex settings
        Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

        Settings.chunk_size = 512
        Settings.chunk_overlap = 50
        
        # Connect to your running Qdrant Docker container
        self.qdrant_client = QdrantClient(
                                url=f"http://{os.getenv('QDRANT_HOST', 'localhost')}:{os.getenv('QDRANT_PORT', '6333')}"   
                                          )

        # Create the vector store
        self.vector_store = QdrantVectorStore(
            client=self.qdrant_client,
            collection_name="transfi_docs"
        )
        
    async def create_index(self, pages_data: List[PageData]) -> tuple[VectorStoreIndex, IngestionMetrics]:
        """Create vector index from scraped data"""
        metrics = IngestionMetrics()    
        # Create documents for LlamaIndex
        documents = []
        for page in pages_data:
            doc = Document(
                text=page.long_description,
                metadata={
                    'title': page.title,
                    'url': page.url,
                    'short_description': page.short_description,
                    'scraped_at': page.scraped_at
                }
            )
            documents.append(doc)
        
        # Chunk documents
        logger.info("Chunking documents...")
        chunk_start = time.time()
        node_parser = SentenceSplitter(
            chunk_size=Settings.chunk_size,
            chunk_overlap=Settings.chunk_overlap
        )
        nodes = node_parser.get_nodes_from_documents(documents)
        metrics.total_chunks = len(nodes)
        
        # Estimate tokens (rough estimate: 1 token ≈ 4 chars)
        total_chars = sum(len(node.text) for node in nodes)
        metrics.total_tokens = total_chars // 4
        
        logger.info(f"Created {metrics.total_chunks} chunks with ~{metrics.total_tokens} tokens")
        
        # Create embeddings and index
        logger.info("Generating embeddings and creating index...")
        embed_start = time.time()
        
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            show_progress=True
        )
        
        metrics.embedding_time = time.time() - embed_start
        
        # Persist index
        index_start = time.time()
        metrics.indexing_time = time.time() - index_start
        
        return index, metrics


async def main(url: str):
    """Main ingestion pipeline"""
    start_time = time.time()
    metrics = IngestionMetrics()
    
    print("\n" + "="*50)
    print("TransFi RAG Ingestion Pipeline")
    print("="*50 + "\n")
    
    # Step 1: Scrape website
    logger.info("Starting web scraping...")
    async with AsyncWebScraper(url, max_concurrent=5) as scraper:
        scrape_start = time.time()
        pages_data, errors = await scraper.scrape_all(url)
        scrape_time = time.time() - scrape_start
        
        metrics.pages_scraped = len(pages_data)
        metrics.pages_failed = len(errors)
        metrics.errors = errors
        metrics.avg_scraping_time = scrape_time / max(len(pages_data), 1)
    
    if not pages_data:
        logger.error("No pages scraped successfully. Exiting.")
        return
    
    # Step 2: Create index
    logger.info("Creating vector index...")
    indexer = RAGIndexer()
    index, index_metrics = await indexer.create_index(pages_data)
    
    # Combine metrics
    metrics.total_chunks = index_metrics.total_chunks
    metrics.total_tokens = index_metrics.total_tokens
    metrics.embedding_time = index_metrics.embedding_time
    metrics.indexing_time = index_metrics.indexing_time
    metrics.total_time = time.time() - start_time
    
    # Print metrics
    print("\n" + "="*50)
    print("=== Ingestion Metrics ===")
    print("="*50)
    print(f"Total Time: {metrics.total_time:.1f}s")
    print(f"Pages Scraped: {metrics.pages_scraped}")
    print(f"Pages Failed: {metrics.pages_failed}")
    print(f"Total Chunks Created: {metrics.total_chunks}")
    print(f"Total Tokens Processed: {metrics.total_tokens:,}")
    print(f"Embedding Generation Time: {metrics.embedding_time:.1f}s")
    print(f"Indexing Time: {metrics.indexing_time:.1f}s")
    print(f"Average Scraping Time per Page: {metrics.avg_scraping_time:.1f}s")
    
    if metrics.errors:
        print(f"\nErrors ({len(metrics.errors)}):")
        for error in metrics.errors[:5]:  # Show first 5 errors
            print(f"  - {error}")
        if len(metrics.errors) > 5:
            print(f"  ... and {len(metrics.errors) - 5} more")
    
    print("="*50 + "\n")
    
    logger.info("Ingestion complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest TransFi website content for RAG")
    parser.add_argument(
        '--url',
        type=str,
        default='https://www.transfi.com',
        help='Base URL to scrape (default: https://www.transfi.com)'
    )
    
    args = parser.parse_args()
    
    asyncio.run(main(args.url))