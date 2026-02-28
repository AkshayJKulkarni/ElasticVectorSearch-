"""
Elasticsearch Index Creation Script for RAG Chatbot Demo

This script creates an Elasticsearch index with dense_vector support for
semantic search capabilities. It handles connection management, index
deletion if exists, and proper error handling.

Dense Vector Explanation:
- Dense vectors are continuous representations of text meaning
- Each vector has 1536 dimensions (for text-embedding-3-small model)
- Vectors are stored in Elasticsearch and indexed for fast search
- Used for semantic similarity search (not just keyword matching)

Cosine Similarity Explanation:
- Measures the angle between two vectors in high-dimensional space
- Returns values from -1 to 1 (typically 0 to 1 for text embeddings)
- 0.95+ indicates texts are very similar in meaning
- More efficient than Euclidean distance for high-dimensional data
- Invariant to vector magnitude (only cares about direction)
"""

import os
import sys
from elasticsearch import Elasticsearch
from elasticsearch.exceptions import NotFoundError, ConnectionError
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def get_elasticsearch_connection():
    """
    Establish connection to Elasticsearch using environment variables.
    
    Environment variables expected:
    - ELASTICSEARCH_HOST: Elasticsearch server host (default: localhost)
    - ELASTICSEARCH_PORT: Elasticsearch server port (default: 9200)
    - ELASTICSEARCH_USER: Elasticsearch username (default: elastic)
    - ELASTICSEARCH_PASSWORD: Elasticsearch password (default: changeme)
    - ELASTICSEARCH_USE_SSL: Use HTTPS (default: False)
    
    Returns:
        Elasticsearch: Connected Elasticsearch client
        
    Raises:
        ConnectionError: If unable to connect to Elasticsearch
    """
    # Read configuration from environment variables
    es_host = os.getenv("ELASTICSEARCH_HOST", "localhost")
    es_port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
    es_user = os.getenv("ELASTICSEARCH_USER", "elastic")
    es_password = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
    es_use_ssl = os.getenv("ELASTICSEARCH_USE_SSL", "False").lower() == "true"
    
    # Construct connection URL
    protocol = "https" if es_use_ssl else "http"
    elasticsearch_url = f"{protocol}://{es_host}:{es_port}"
    
    try:
        # Initialize Elasticsearch client with basic authentication
        es_client = Elasticsearch(
            hosts=[elasticsearch_url],
            basic_auth=(es_user, es_password),
            verify_certs=False,  # Set to True in production with valid certificates
            ssl_show_warn=False
        )
        
        # Test connection by fetching cluster info
        es_client.info()
        print(f"✓ Successfully connected to Elasticsearch at {elasticsearch_url}")
        return es_client
        
    except ConnectionError as e:
        print(f"✗ Failed to connect to Elasticsearch: {str(e)}")
        print(f"  Make sure Elasticsearch is running at {elasticsearch_url}")
        sys.exit(1)
    except Exception as e:
        print(f"✗ Unexpected error connecting to Elasticsearch: {str(e)}")
        sys.exit(1)


def delete_existing_index(es_client, index_name):
    """
    Delete an existing index if it exists (for fresh start).
    
    Args:
        es_client (Elasticsearch): Connected Elasticsearch client
        index_name (str): Name of the index to delete
    """
    try:
        if es_client.indices.exists(index=index_name):
            es_client.indices.delete(index=index_name)
            print(f"✓ Deleted existing index: {index_name}")
        else:
            print(f"  Index '{index_name}' does not exist (creating new)")
    except Exception as e:
        print(f"✗ Error checking/deleting index: {str(e)}")
        sys.exit(1)


def create_index_with_mappings(es_client, index_name):
    """
    Create Elasticsearch index with dense_vector field configuration.
    
    This function creates an index with:
    - Dense vector field for semantic search (1536 dimensions)
    - Text field for storing document content
    - Keyword field for source metadata
    
    Args:
        es_client (Elasticsearch): Connected Elasticsearch client
        index_name (str): Name of the index to create
        
    Raises:
        Exception: If index creation fails
    """
    # Define the index configuration with mappings
    index_config = {
        "settings": {
            # Index performance tuning
            "number_of_shards": 1,      # Single shard for demo (increase for production)
            "number_of_replicas": 0,    # No replication for demo
            "index.knn": True,          # Enable k-nearest neighbor search support
        },
        "mappings": {
            "properties": {
                # Dense vector field for storing embeddings
                # This is the core of semantic search
                "content_vector": {
                    "type": "dense_vector",
                    "dims": 1536,           # Dimension of text-embedding-3-small vectors
                    "index": True,          # Create index for fast kNN search
                    "similarity": "cosine"  # Use cosine similarity metric
                    # Cosine similarity: measures angle between vectors
                    # Result range: 0-1 (1 = identical direction/meaning)
                    # Better than L2 distance for high-dimensional embeddings
                },
                
                # Text field for storing the original document content
                "content": {
                    "type": "text",
                    "analyzer": "standard"  # Standard tokenizer for text analysis
                },
                
                # Keyword field for document source metadata
                # Not analyzed, matched exactly for filtering
                "source": {
                    "type": "keyword"
                }
            }
        }
    }
    
    try:
        # Create the index with the specified configuration
        es_client.indices.create(index=index_name, body=index_config)
        print(f"✓ Successfully created index: {index_name}")
        print()
        print("Index Configuration:")
        print(f"  - Vector field: content_vector")
        print(f"  - Vector dimensions: 1536")
        print(f"  - Similarity metric: cosine")
        print(f"  - Text field: content (analyzed)")
        print(f"  - Keyword field: source (not analyzed)")
        print()
        
    except Exception as e:
        print(f"✗ Error creating index: {str(e)}")
        sys.exit(1)


def verify_index_creation(es_client, index_name):
    """
    Verify that the index was created correctly with proper mappings.
    
    Args:
        es_client (Elasticsearch): Connected Elasticsearch client
        index_name (str): Name of the index to verify
        
    Returns:
        bool: True if index exists with correct mappings
    """
    try:
        # Check if index exists
        if not es_client.indices.exists(index=index_name):
            print(f"✗ Index '{index_name}' was not created successfully")
            return False
        
        # Get the index mappings to verify structure
        mappings = es_client.indices.get_mapping(index=index_name)
        properties = mappings[index_name]["mappings"]["properties"]
        
        # Verify required fields exist
        required_fields = ["content_vector", "content", "source"]
        for field in required_fields:
            if field not in properties:
                print(f"✗ Missing required field: {field}")
                return False
        
        # Verify dense_vector configuration
        vector_config = properties["content_vector"]
        expected_dims = 1536
        if vector_config.get("dims") != expected_dims:
            print(f"✗ Vector dimensions mismatch: expected {expected_dims}, got {vector_config.get('dims')}")
            return False
        
        if vector_config.get("similarity") != "cosine":
            print(f"✗ Similarity metric mismatch: expected 'cosine', got {vector_config.get('similarity')}")
            return False
        
        print(f"✓ Index verification successful")
        return True
        
    except Exception as e:
        print(f"✗ Error verifying index: {str(e)}")
        return False


def get_index_statistics(es_client, index_name):
    """
    Retrieve statistics about the created index.
    
    Args:
        es_client (Elasticsearch): Connected Elasticsearch client
        index_name (str): Name of the index
    """
    try:
        stats = es_client.indices.stats(index=index_name)
        index_stats = stats["indices"][index_name]
        
        doc_count = index_stats["primaries"]["docs"]["count"]
        size_bytes = index_stats["primaries"]["store"]["size_in_bytes"]
        
        print()
        print("Index Statistics:")
        print(f"  - Document count: {doc_count}")
        print(f"  - Index size: {size_bytes} bytes")
        
    except Exception as e:
        print(f"Note: Could not retrieve index statistics: {str(e)}")


def main():
    """
    Main function to orchestrate index creation.
    
    Workflow:
    1. Connect to Elasticsearch
    2. Delete existing index (if any)
    3. Create new index with dense_vector mappings
    4. Verify index was created correctly
    5. Display statistics
    """
    print("=" * 70)
    print("Elasticsearch Index Creation for RAG Chatbot Demo")
    print("=" * 70)
    print()
    
    # Configuration
    index_name = "rag_chatbot_demo"
    
    try:
        # Step 1: Connect to Elasticsearch
        print("Step 1: Connecting to Elasticsearch...")
        es_client = get_elasticsearch_connection()
        print()
        
        # Step 2: Delete existing index if present
        print("Step 2: Checking for existing index...")
        delete_existing_index(es_client, index_name)
        print()
        
        # Step 3: Create new index with mappings
        print("Step 3: Creating index with dense_vector mappings...")
        create_index_with_mappings(es_client, index_name)
        print()
        
        # Step 4: Verify index creation
        print("Step 4: Verifying index configuration...")
        if verify_index_creation(es_client, index_name):
            print()
            
            # Step 5: Display statistics
            get_index_statistics(es_client, index_name)
            
            print()
            print("=" * 70)
            print("✓ INDEX CREATION SUCCESSFUL")
            print("=" * 70)
            print()
            print("Index ready for semantic search with dense vectors!")
            print(f"Index name: {index_name}")
            print("Vector field: content_vector (1536 dims, cosine similarity)")
            print()
            return 0
        else:
            print()
            print("✗ Index verification failed")
            return 1
            
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
