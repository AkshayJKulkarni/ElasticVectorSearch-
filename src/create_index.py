"""
Elasticsearch index creation module.

This module creates the Elasticsearch index with proper mappings for
dense vector fields and text fields for RAG applications.
"""

from elasticsearch import Elasticsearch
from elasticsearch.exceptions import NotFoundError
import logging
from src.config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_elasticsearch_client() -> Elasticsearch:
    """
    Initialize and return Elasticsearch client.
    
    Returns:
        Elasticsearch: Connected Elasticsearch client instance
        
    Raises:
        Exception: If connection to Elasticsearch fails
    """
    try:
        # Create Elasticsearch client with authentication
        es_client = Elasticsearch(
            hosts=[Config.get_elasticsearch_url()],
            basic_auth=(Config.ELASTICSEARCH_USER, Config.ELASTICSEARCH_PASSWORD),
            verify_certs=Config.ELASTICSEARCH_VERIFY_CERTS,
            ssl_show_warn=False
        )
        
        # Test connection
        es_client.info()
        logger.info("✓ Successfully connected to Elasticsearch")
        return es_client
        
    except Exception as e:
        logger.error(f"✗ Failed to connect to Elasticsearch: {str(e)}")
        raise


def create_index(es_client: Elasticsearch, index_name: str = Config.INDEX_NAME) -> bool:
    """
    Create Elasticsearch index with dense_vector field mappings.
    
    The index includes:
    - dense_vector field for storing embeddings (cosine similarity)
    - text fields for content storage and metadata
    
    Args:
        es_client (Elasticsearch): Elasticsearch client instance
        index_name (str): Name of the index to create
        
    Returns:
        bool: True if index created successfully, False if already exists
    """
    # Delete existing index if it exists (fresh start)
    try:
        es_client.indices.delete(index=index_name)
        logger.info(f"Deleted existing index: {index_name}")
    except NotFoundError:
        logger.info(f"Index {index_name} does not exist, creating new one")
    
    # Define index settings and mappings
    index_config = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            # Tune for kNN search performance
            "index.knn": True,
        },
        "mappings": {
            "properties": {
                # Dense vector field for semantic search
                "content_vector": {
                    "type": "dense_vector",
                    "dims": Config.VECTOR_DIMENSION,
                    "index": True,
                    "similarity": Config.SIMILARITY_METRIC,  # cosine similarity
                },
                # Original document content
                "content": {
                    "type": "text",
                    "analyzer": "standard",
                },
                # Metadata: document source/title
                "metadata": {
                    "type": "keyword",  # Not analyzed, matched exactly
                },
                # Document ID for reference
                "doc_id": {
                    "type": "keyword",
                },
                # Chunk index for tracking document segments
                "chunk_index": {
                    "type": "integer",
                },
                # Timestamp for versioning
                "created_at": {
                    "type": "date",
                },
            }
        }
    }
    
    try:
        # Create index with configuration
        es_client.indices.create(index=index_name, body=index_config)
        logger.info(f"✓ Successfully created index: {index_name}")
        logger.info(f"  - Vector field: content_vector ({Config.VECTOR_DIMENSION} dims)")
        logger.info(f"  - Similarity metric: {Config.SIMILARITY_METRIC}")
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to create index: {str(e)}")
        raise


def verify_index(es_client: Elasticsearch, index_name: str = Config.INDEX_NAME) -> bool:
    """
    Verify that index exists and has proper mappings.
    
    Args:
        es_client (Elasticsearch): Elasticsearch client instance
        index_name (str): Name of the index to verify
        
    Returns:
        bool: True if index exists and is properly configured
    """
    try:
        # Check if index exists
        exists = es_client.indices.exists(index=index_name)
        
        if not exists:
            logger.warning(f"Index {index_name} does not exist")
            return False
        
        # Get mappings to verify structure
        mappings = es_client.indices.get_mapping(index=index_name)
        properties = mappings[index_name]["mappings"]["properties"]
        
        # Check for required fields
        required_fields = ["content_vector", "content", "metadata"]
        missing_fields = [field for field in required_fields if field not in properties]
        
        if missing_fields:
            logger.warning(f"Missing fields in index: {missing_fields}")
            return False
        
        logger.info(f"✓ Index {index_name} verified successfully")
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to verify index: {str(e)}")
        return False


def get_index_stats(es_client: Elasticsearch, index_name: str = Config.INDEX_NAME) -> dict:
    """
    Retrieve index statistics and document count.
    
    Args:
        es_client (Elasticsearch): Elasticsearch client instance
        index_name (str): Name of the index
        
    Returns:
        dict: Index statistics including document count and size
    """
    try:
        stats = es_client.indices.stats(index=index_name)
        index_stats = stats["indices"][index_name]
        
        return {
            "doc_count": index_stats["primaries"]["docs"]["count"],
            "deleted_docs": index_stats["primaries"]["docs"]["deleted"],
            "size_bytes": index_stats["primaries"]["store"]["size_in_bytes"],
        }
    except Exception as e:
        logger.error(f"Failed to retrieve index stats: {str(e)}")
        return {}


if __name__ == "__main__":
    """
    Main entry point for index creation.
    Run this script to initialize the Elasticsearch index.
    """
    try:
        # Initialize Elasticsearch client
        es = get_elasticsearch_client()
        
        # Create index with proper mappings
        create_index(es)
        
        # Verify index was created successfully
        if verify_index(es):
            stats = get_index_stats(es)
            print(f"\nIndex Statistics:")
            print(f"Documents: {stats.get('doc_count', 0)}")
            print(f"Size: {stats.get('size_bytes', 0)} bytes")
        
    except Exception as e:
        logger.error(f"Failed to initialize index: {str(e)}")
        exit(1)
