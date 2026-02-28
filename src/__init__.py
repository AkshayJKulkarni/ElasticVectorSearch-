"""
RAG Chatbot - Retrieval-Augmented Generation with Elasticsearch & OpenAI

A production-grade implementation of semantic search and RAG chatbot.

Modules:
    - config: Configuration management
    - create_index: Elasticsearch index creation and management
    - ingest: Document ingestion pipeline
    - search: Semantic search functionality
    - rag_chat: RAG chat engine
"""

__version__ = "1.0.0"
__author__ = "RAG Chatbot Team"
__description__ = "Production RAG Chatbot with Elasticsearch & OpenAI"

# Make key classes available at package level
from src.config import Config
from src.rag_chat import RAGChatEngine, RAGResponse
from src.search import SemanticSearcher

__all__ = [
    "Config",
    "RAGChatEngine",
    "RAGResponse",
    "SemanticSearcher",
]
