"""
Configuration management for the RAG chatbot application.

This module handles loading environment variables and providing centralized
configuration for Elasticsearch, OpenAI, and application settings.
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """
    Configuration class for RAG chatbot application.
    
    Loads settings from environment variables with sensible defaults.
    All sensitive credentials (API keys, passwords) should be in .env
    """
    
    # Elasticsearch Configuration
    ELASTICSEARCH_HOST: str = os.getenv("ELASTICSEARCH_HOST", "localhost")
    ELASTICSEARCH_PORT: int = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
    ELASTICSEARCH_USER: Optional[str] = os.getenv("ELASTICSEARCH_USER", "elastic")
    ELASTICSEARCH_PASSWORD: Optional[str] = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
    ELASTICSEARCH_USE_SSL: bool = os.getenv("ELASTICSEARCH_USE_SSL", "False").lower() == "true"
    ELASTICSEARCH_VERIFY_CERTS: bool = os.getenv("ELASTICSEARCH_VERIFY_CERTS", "False").lower() == "true"
    
    # Index Configuration
    INDEX_NAME: str = os.getenv("INDEX_NAME", "rag-documents")
    VECTOR_FIELD: str = "content_vector"
    VECTOR_DIMENSION: int = 1536  # text-embedding-3-small dimension
    SIMILARITY_METRIC: str = "cosine"  # Options: cosine, dot_product, l2_norm
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_EMBEDDING_MODEL: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    OPENAI_CHAT_MODEL: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    OPENAI_API_VERSION: str = os.getenv("OPENAI_API_VERSION", "2024-02-15-preview")
    
    # RAG Configuration
    TOP_K: int = int(os.getenv("TOP_K", "5"))  # Number of documents to retrieve
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))  # Min similarity score
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))  # Document chunk size in tokens
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))  # Overlap between chunks
    
    # Application Configuration
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    @classmethod
    def validate(cls) -> bool:
        """
        Validate essential configuration parameters.
        
        Returns:
            bool: True if all critical configs are present, False otherwise
        """
        required_keys = ["OPENAI_API_KEY"]
        missing_keys = [key for key in required_keys if not getattr(cls, key)]
        
        if missing_keys:
            print(f"Warning: Missing environment variables: {', '.join(missing_keys)}")
            return False
        
        return True
    
    @classmethod
    def get_elasticsearch_url(cls) -> str:
        """
        Build Elasticsearch connection URL from configuration.
        
        Returns:
            str: Complete Elasticsearch URL
        """
        protocol = "https" if cls.ELASTICSEARCH_USE_SSL else "http"
        return f"{protocol}://{cls.ELASTICSEARCH_HOST}:{cls.ELASTICSEARCH_PORT}"


if __name__ == "__main__":
    # Validate configuration on import
    print("RAG Chatbot Configuration Loaded:")
    print(f"Elasticsearch: {Config.get_elasticsearch_url()}")
    print(f"Index: {Config.INDEX_NAME}")
    print(f"Embedding Model: {Config.OPENAI_EMBEDDING_MODEL}")
    print(f"Chat Model: {Config.OPENAI_CHAT_MODEL}")
    print(f"Top-K: {Config.TOP_K}")
    print(f"Configuration Valid: {Config.validate()}")
