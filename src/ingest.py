"""
Data ingestion module for RAG chatbot.

This module handles:
- Reading documents from various sources
- Chunking documents for optimal retrieval
- Generating embeddings using OpenAI
- Ingesting chunks into Elasticsearch
"""

import logging
from typing import List, Generator
from datetime import datetime
from elasticsearch import Elasticsearch
from openai import OpenAI
import re

from src.config import Config
from src.create_index import get_elasticsearch_client

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentChunker:
    """
    Splits large documents into overlapping chunks for better retrieval.
    
    Attributes:
        chunk_size (int): Target size of each chunk in characters
        overlap (int): Number of overlapping characters between chunks
    """
    
    def __init__(self, chunk_size: int = Config.CHUNK_SIZE, overlap: int = Config.CHUNK_OVERLAP):
        """
        Initialize the document chunker.
        
        Args:
            chunk_size (int): Size of each chunk in characters
            overlap (int): Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, doc_id: str = "default") -> List[dict]:
        """
        Split text into overlapping chunks.
        
        Args:
            text (str): Text to chunk
            doc_id (str): Document identifier
            
        Returns:
            List[dict]: List of chunk dictionaries with content and metadata
        """
        # Clean text: remove extra whitespace and newlines
        text = re.sub(r'\s+', ' ', text).strip()
        
        if len(text) <= self.chunk_size:
            return [{
                "content": text,
                "doc_id": doc_id,
                "chunk_index": 0,
            }]
        
        chunks = []
        chunk_index = 0
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # Try to break at sentence boundary for better semantics
            if end < len(text):
                # Look for last period/sentence break within 100 chars of target end
                last_period = text.rfind(".", max(start, end - 100), end)
                if last_period > start:
                    end = last_period + 1
            
            chunk = {
                "content": text[start:end].strip(),
                "doc_id": doc_id,
                "chunk_index": chunk_index,
            }
            
            chunks.append(chunk)
            chunk_index += 1
            
            # Move start position for next chunk (with overlap)
            start = end - self.overlap
        
        logger.info(f"Split document '{doc_id}' into {len(chunks)} chunks")
        return chunks


class EmbeddingGenerator:
    """
    Generates embeddings for text using OpenAI API.
    
    Attributes:
        client (OpenAI): OpenAI API client
        model (str): Model name for embeddings
    """
    
    def __init__(self, api_key: str = Config.OPENAI_API_KEY):
        """
        Initialize embedding generator with OpenAI client.
        
        Args:
            api_key (str): OpenAI API key
        """
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set in environment variables")
        
        self.client = OpenAI(api_key=api_key)
        self.model = Config.OPENAI_EMBEDDING_MODEL
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding vector for given text.
        
        Args:
            text (str): Text to embed
            
        Returns:
            List[float]: Embedding vector (1536 dimensions for text-embedding-3-small)
            
        Raises:
            Exception: If API call fails
        """
        try:
            # Call OpenAI embedding API
            response = self.client.embeddings.create(
                input=text,
                model=self.model,
            )
            
            # Extract embedding from response
            embedding = response.data[0].embedding
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently.
        
        Args:
            texts (List[str]): List of texts to embed
            
        Returns:
            List[List[float]]: List of embedding vectors
        """
        try:
            # OpenAI API supports batch embeddings
            response = self.client.embeddings.create(
                input=texts,
                model=self.model,
            )
            
            # Sort by index to maintain order
            embeddings = sorted(response.data, key=lambda x: x.index)
            return [item.embedding for item in embeddings]
            
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {str(e)}")
            raise


class DocumentIngester:
    """
    Ingests documents with embeddings into Elasticsearch.
    """
    
    def __init__(self, es_client: Elasticsearch, embedding_gen: EmbeddingGenerator):
        """
        Initialize document ingester.
        
        Args:
            es_client (Elasticsearch): Elasticsearch client
            embedding_gen (EmbeddingGenerator): Embedding generator instance
        """
        self.es = es_client
        self.embedder = embedding_gen
        self.chunker = DocumentChunker()
    
    def ingest_document(self, content: str, metadata: str = "document", doc_id: str = None) -> int:
        """
        Ingest a document into Elasticsearch with embeddings.
        
        Args:
            content (str): Document content
            metadata (str): Document metadata (source/title)
            doc_id (str): Document ID (auto-generated if not provided)
            
        Returns:
            int: Number of chunks ingested
        """
        if not doc_id:
            doc_id = f"doc_{int(datetime.now().timestamp())}"
        
        # Stage 1: Chunk the document
        logger.info(f"Processing document: {doc_id}")
        chunks = self.chunker.chunk_text(content, doc_id)
        
        # Stage 2: Generate embeddings for all chunks
        logger.info(f"Generating embeddings for {len(chunks)} chunks...")
        chunk_contents = [chunk["content"] for chunk in chunks]
        embeddings = self.embedder.generate_embeddings_batch(chunk_contents)
        
        # Stage 3: Ingest into Elasticsearch
        logger.info(f"Ingesting {len(chunks)} chunks into Elasticsearch...")
        ingested_count = 0
        
        for chunk, embedding in zip(chunks, embeddings):
            # Prepare document for Elasticsearch
            doc = {
                "content": chunk["content"],
                "content_vector": embedding,
                "metadata": metadata,
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk["chunk_index"],
                "created_at": datetime.now().isoformat(),
            }
            
            try:
                # Index document in Elasticsearch
                result = self.es.index(index=Config.INDEX_NAME, body=doc)
                ingested_count += 1
                
                if (ingested_count % 10) == 0:
                    logger.info(f"  Ingested {ingested_count} chunks...")
                    
            except Exception as e:
                logger.error(f"Failed to ingest chunk: {str(e)}")
                continue
        
        logger.info(f"✓ Successfully ingested {ingested_count}/{len(chunks)} chunks")
        return ingested_count
    
    def ingest_documents_from_file(self, filepath: str, metadata: str = None) -> int:
        """
        Read documents from file and ingest them.
        
        Expects file with documents separated by newlines or paragraphs.
        
        Args:
            filepath (str): Path to document file
            metadata (str): Metadata for documents
            
        Returns:
            int: Total number of chunks ingested
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split by double newlines for separate documents
            documents = content.split("\n\n")
            
            total_ingested = 0
            for idx, doc_content in enumerate(documents):
                if doc_content.strip():
                    doc_metadata = metadata or f"doc_{idx}"
                    ingested = self.ingest_document(
                        doc_content.strip(),
                        metadata=doc_metadata,
                        doc_id=f"file_doc_{idx}"
                    )
                    total_ingested += ingested
            
            return total_ingested
            
        except Exception as e:
            logger.error(f"Failed to ingest from file: {str(e)}")
            raise


def ingest_sample_documents():
    """
    Main ingestion function: Read from data/docs.txt and ingest into Elasticsearch.
    """
    try:
        # Initialize components
        es_client = get_elasticsearch_client()
        embedding_gen = EmbeddingGenerator()
        ingester = DocumentIngester(es_client, embedding_gen)
        
        # Ingest documents from file
        print("\n📄 Starting document ingestion...")
        total = ingester.ingest_documents_from_file(
            filepath="data/docs.txt",
            metadata="knowledge_base"
        )
        
        print(f"\n✓ Ingestion complete: {total} chunks indexed")
        
        # Verify ingestion
        response = es_client.search(
            index=Config.INDEX_NAME,
            body={"query": {"match_all": {}}, "size": 0}
        )
        doc_count = response["hits"]["total"]["value"]
        print(f"  Total documents in index: {doc_count}")
        
    except Exception as e:
        logger.error(f"Ingestion pipeline failed: {str(e)}")
        exit(1)


if __name__ == "__main__":
    """
    Main entry point for data ingestion.
    Run this script to load documents into Elasticsearch.
    """
    ingest_sample_documents()
