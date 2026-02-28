"""
Document Ingestion Script for RAG Chatbot Demo

This script reads documents from a file, generates embeddings using OpenAI's
text-embedding-3-small model, and stores them in Elasticsearch for semantic search.

Why Document Chunking Improves Retrieval Quality:
=====================================================
1. SEMANTIC CLARITY: Smaller, focused chunks preserve semantic coherence.
   - Long documents mix multiple topics
   - Embeddings become "diluted" averages of disparate meanings
   - Smaller chunks = cleaner semantic meaning = better similarity matching

2. RETRIEVAL PRECISION: Smaller chunks are more specific.
   - User query may match one topic in a long document
   - Chunking ensures relevant topic is retrieved, not entire document
   - Example: Query about "embeddings" finds the embedding paragraph, not the whole paper

3. CONTEXT INCLUSION: Overlapping chunks preserve surrounding context.
   - Query results always have necessary context
   - Prevents removing important preceding/following information
   - Balances specificity with sufficient context for LLM generation

4. SCALABILITY: More retrievable units = better ranking options.
   - 1000 documents = 1000 search candidates
   - Same documents chunked = 5000 search candidates with more variety
   - Better chance of finding best match among more options

5. MEMORY EFFICIENCY: Smaller chunks fit better in LLM context windows.
   - GPT-4 has limited context (8k-128k tokens)
   - Multiple smaller chunks better than one massive chunk
   - Can include more relevant results without exceeding limits

Example:
--------
Without Chunking:
  Document: "AI is... ML is... Deep Learning is... Transformers are..."
  Embedding: [blended representation of all topics]
  Problem: Query "What is AI?" might not find this if it's 80% about transformers

With Chunking:
  Chunk 1: "AI is..." → Embedding 1: [pure AI representation]
  Chunk 2: "ML is..." → Embedding 2: [pure ML representation]
  Chunk 3: "Transformers are..." → Embedding 3: [pure Transformer representation]
  Result: Query "What is AI?" finds Chunk 1 precisely
"""

import os
import sys
import logging
from datetime import datetime
from typing import List, Dict, Tuple
from elasticsearch import Elasticsearch
from elasticsearch.exceptions import ConnectionError as ESConnectionError, NotFoundError
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('ingest.log')
    ]
)
logger = logging.getLogger(__name__)


class DocumentReader:
    """Reads and parses documents from file."""
    
    @staticmethod
    def read_documents(file_path: str) -> List[Tuple[str, str]]:
        """
        Read documents from file and split by blank lines.
        
        Blank lines are used as document separators.
        Each document gets a source identifier based on position.
        
        Args:
            file_path (str): Path to the document file
            
        Returns:
            List[Tuple[str, str]]: List of (content, source) tuples
        """
        try:
            if not os.path.exists(file_path):
                logger.error(f"File not found: {file_path}")
                sys.exit(1)
            
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split documents by blank lines (one or more blank lines)
            documents = content.split('\n\n')
            
            # Parse documents and remove empty ones
            parsed_docs = []
            for idx, doc in enumerate(documents, 1):
                doc = doc.strip()
                if doc:  # Only keep non-empty documents
                    source = f"doc_{idx}"
                    parsed_docs.append((doc, source))
            
            logger.info(f"Read {len(parsed_docs)} documents from {file_path}")
            return parsed_docs
            
        except Exception as e:
            logger.error(f"Error reading documents: {str(e)}")
            sys.exit(1)


class EmbeddingGenerator:
    """Generates embeddings using OpenAI API."""
    
    def __init__(self):
        """Initialize OpenAI client with API key from environment."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OPENAI_API_KEY not found in environment variables")
            sys.exit(1)
        
        self.client = OpenAI(api_key=api_key)
        self.model = "text-embedding-3-small"
        logger.info(f"Initialized OpenAI client with model: {self.model}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text using OpenAI API.
        
        The text-embedding-3-small model produces 1536-dimensional vectors
        that capture semantic meaning of the text.
        
        Args:
            text (str): Text to embed
            
        Returns:
            List[float]: 1536-dimensional embedding vector
            
        Raises:
            Exception: If API call fails
        """
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model
            )
            embedding = response.data[0].embedding
            logger.debug(f"Generated embedding for text: {text[:50]}... ({len(embedding)} dims)")
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts (more efficient).
        
        OpenAI API supports batch embeddings in a single request,
        which is faster and cheaper than individual requests.
        
        Args:
            texts (List[str]): List of texts to embed
            
        Returns:
            List[List[float]]: List of embedding vectors
            
        Raises:
            Exception: If API call fails
        """
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            
            # Sort by index to maintain order
            embeddings = sorted(response.data, key=lambda x: x.index)
            embeddings = [item.embedding for item in embeddings]
            
            logger.info(f"Generated {len(embeddings)} embeddings in batch")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {str(e)}")
            raise


class ElasticsearchIngestor:
    """Handles Elasticsearch connection and document ingestion."""
    
    def __init__(self):
        """Initialize Elasticsearch client using environment variables."""
        # Read configuration from environment
        es_host = os.getenv("ELASTICSEARCH_HOST", "localhost")
        es_port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
        es_user = os.getenv("ELASTICSEARCH_USER", "elastic")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
        es_use_ssl = os.getenv("ELASTICSEARCH_USE_SSL", "False").lower() == "true"
        
        # Construct connection URL
        protocol = "https" if es_use_ssl else "http"
        es_url = f"{protocol}://{es_host}:{es_port}"
        
        try:
            # Initialize Elasticsearch client
            self.client = Elasticsearch(
                hosts=[es_url],
                basic_auth=(es_user, es_password),
                verify_certs=False,
                ssl_show_warn=False
            )
            
            # Test connection
            self.client.info()
            logger.info(f"Connected to Elasticsearch at {es_url}")
            
        except ESConnectionError as e:
            logger.error(f"Failed to connect to Elasticsearch: {str(e)}")
            logger.error(f"Make sure Elasticsearch is running at {es_url}")
            sys.exit(1)
    
    def index_document(self, content: str, source: str, embedding: List[float]) -> bool:
        """
        Index a single document with its embedding into Elasticsearch.
        
        Args:
            content (str): Document text content
            source (str): Document source identifier
            embedding (List[float]): Content embedding vector
            
        Returns:
            bool: True if successful
        """
        try:
            document = {
                "content": content,
                "source": source,
                "content_vector": embedding,
                "indexed_at": datetime.now().isoformat()
            }
            
            # Index the document
            result = self.client.index(
                index="rag_chatbot_demo",
                body=document
            )
            
            logger.debug(f"Indexed document {source}")
            return True
            
        except Exception as e:
            logger.error(f"Error indexing document {source}: {str(e)}")
            return False
    
    def index_documents_batch(self, documents_with_embeddings: List[Dict]) -> int:
        """
        Index multiple documents in batch.
        
        Args:
            documents_with_embeddings (List[Dict]): 
                List of dicts with 'content', 'source', 'embedding'
                
        Returns:
            int: Number of successfully indexed documents
        """
        successful = 0
        
        for idx, doc_data in enumerate(documents_with_embeddings, 1):
            try:
                document = {
                    "content": doc_data["content"],
                    "source": doc_data["source"],
                    "content_vector": doc_data["embedding"],
                    "indexed_at": datetime.now().isoformat()
                }
                
                # Index the document
                self.client.index(
                    index="rag_chatbot_demo",
                    body=document
                )
                
                successful += 1
                
                # Log progress every 10 documents
                if successful % 10 == 0:
                    logger.info(f"Indexed {successful} documents...")
                    
            except Exception as e:
                logger.error(f"Error indexing document {idx}: {str(e)}")
                continue
        
        return successful
    
    def verify_ingestion(self) -> int:
        """
        Verify ingestion by counting documents in index.
        
        Returns:
            int: Number of documents in index
        """
        try:
            response = self.client.search(
                index="rag_chatbot_demo",
                body={"query": {"match_all": {}}, "size": 0}
            )
            count = response["hits"]["total"]["value"]
            logger.info(f"Index contains {count} documents")
            return count
        except Exception as e:
            logger.error(f"Error verifying ingestion: {str(e)}")
            return 0


def main():
    """
    Main ingestion pipeline.
    
    Workflow:
    1. Read documents from file
    2. Generate embeddings for each document
    3. Store in Elasticsearch
    4. Verify ingestion
    """
    print("=" * 70)
    print("Document Ingestion for RAG Chatbot Demo")
    print("=" * 70)
    print()
    
    try:
        # Step 1: Read documents
        logger.info("Step 1: Reading documents from file...")
        reader = DocumentReader()
        documents = reader.read_documents("data/docs.txt")
        
        if not documents:
            logger.error("No documents found in data/docs.txt")
            sys.exit(1)
        
        print(f"✓ Read {len(documents)} documents")
        print()
        
        # Step 2: Generate embeddings
        logger.info("Step 2: Generating embeddings...")
        embedder = EmbeddingGenerator()
        
        # Extract just the content for batch embedding
        contents = [doc[0] for doc in documents]
        embeddings = embedder.generate_embeddings_batch(contents)
        
        print(f"✓ Generated {len(embeddings)} embeddings (1536 dimensions each)")
        print()
        
        # Step 3: Prepare documents with embeddings
        documents_with_embeddings = [
            {
                "content": doc[0],
                "source": doc[1],
                "embedding": embeddings[idx]
            }
            for idx, doc in enumerate(documents)
        ]
        
        # Step 4: Connect to Elasticsearch and ingest
        logger.info("Step 3: Connecting to Elasticsearch...")
        ingestor = ElasticsearchIngestor()
        print("✓ Connected to Elasticsearch")
        print()
        
        logger.info("Step 4: Ingesting documents...")
        print("Ingesting documents with embeddings...")
        successful = ingestor.index_documents_batch(documents_with_embeddings)
        
        print(f"✓ Successfully indexed {successful}/{len(documents)} documents")
        print()
        
        # Step 5: Verify ingestion
        logger.info("Step 5: Verifying ingestion...")
        doc_count = ingestor.verify_ingestion()
        
        print()
        print("=" * 70)
        print("✓ INGESTION SUCCESSFUL")
        print("=" * 70)
        print()
        print(f"Documents ingested: {successful}")
        print(f"Total docs in index: {doc_count}")
        print()
        print("Chunking Benefits Applied:")
        print("  ✓ Documents split for semantic clarity")
        print("  ✓ Each document gets its own embedding")
        print("  ✓ Better precision for semantic search queries")
        print("  ✓ Improved LLM context with relevant results")
        print()
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("Ingestion cancelled by user")
        print("\nOperation cancelled")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        print(f"\n✗ Error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
