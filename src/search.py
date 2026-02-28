"""
Semantic search module for RAG chatbot.

This module handles:
- Converting user queries to embeddings
- Performing kNN search on Elasticsearch
- Retrieving and ranking results
- Providing context for the RAG pipeline
"""

import logging
from typing import List, Dict, Tuple
from elasticsearch import Elasticsearch
from openai import OpenAI

from src.config import Config
from src.create_index import get_elasticsearch_client

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticSearcher:
    """
    Performs semantic search using embeddings and kNN search.
    
    Attributes:
        es_client (Elasticsearch): Elasticsearch client
        openai_client (OpenAI): OpenAI API client for embeddings
    """
    
    def __init__(self, es_client: Elasticsearch = None, openai_api_key: str = Config.OPENAI_API_KEY):
        """
        Initialize semantic searcher.
        
        Args:
            es_client (Elasticsearch): Elasticsearch client instance
            openai_api_key (str): OpenAI API key for embeddings
        """
        self.es = es_client or get_elasticsearch_client()
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.embedding_model = Config.OPENAI_EMBEDDING_MODEL
    
    def embed_query(self, query: str) -> List[float]:
        """
        Convert query string to embedding vector.
        
        Args:
            query (str): User query text
            
        Returns:
            List[float]: Query embedding vector
            
        Raises:
            Exception: If embedding generation fails
        """
        try:
            response = self.openai_client.embeddings.create(
                input=query,
                model=self.embedding_model,
            )
            return response.data[0].embedding
            
        except Exception as e:
            logger.error(f"Failed to embed query: {str(e)}")
            raise
    
    def knn_search(
        self,
        query_embedding: List[float],
        k: int = Config.TOP_K,
        index: str = Config.INDEX_NAME,
    ) -> List[Dict]:
        """
        Perform k-nearest neighbor search on Elasticsearch.
        
        Uses the kNN query to find the k most similar documents based on
        cosine similarity of embeddings. This is much more efficient than
        brute-force comparison, especially for large document collections.
        
        Args:
            query_embedding (List[float]): Query embedding vector
            k (int): Number of nearest neighbors to retrieve
            index (str): Elasticsearch index name
            
        Returns:
            List[Dict]: List of matching documents with scores
        """
        try:
            # Construct kNN query
            knn_query = {
                "knn": {
                    "field": Config.VECTOR_FIELD,
                    "query_vector": query_embedding,
                    "k": k,
                    "num_candidates": min(k * 10, 1000),  # Candidates for refinement
                }
            }
            
            # Execute search
            response = self.es.search(
                index=index,
                body=knn_query,
                size=k,
            )
            
            # Extract and format results
            results = []
            for hit in response["hits"]["hits"]:
                results.append({
                    "id": hit["_id"],
                    "content": hit["_source"]["content"],
                    "metadata": hit["_source"].get("metadata", ""),
                    "doc_id": hit["_source"].get("doc_id", ""),
                    "chunk_index": hit["_source"].get("chunk_index", 0),
                    "score": hit["_score"],
                    "similarity": hit["_score"],  # Cosine similarity score
                })
            
            return results
            
        except Exception as e:
            logger.error(f"kNN search failed: {str(e)}")
            raise
    
    def hybrid_search(
        self,
        query: str,
        query_embedding: List[float],
        k: int = Config.TOP_K,
        index: str = Config.INDEX_NAME,
    ) -> List[Dict]:
        """
        Perform hybrid search combining kNN and keyword search.
        
        This can improve results by balancing semantic and keyword matching,
        though for pure RAG, kNN search is typically sufficient.
        
        Args:
            query (str): User query text
            query_embedding (List[float]): Query embedding vector
            k (int): Number of results to retrieve
            index (str): Elasticsearch index name
            
        Returns:
            List[Dict]: Combined and ranked results
        """
        try:
            # Combine kNN with boolean query for keyword matching
            hybrid_query = {
                "query": {
                    "bool": {
                        "must": [
                            {
                                "knn": {
                                    "field": Config.VECTOR_FIELD,
                                    "query_vector": query_embedding,
                                    "k": k,
                                    "num_candidates": min(k * 10, 1000),
                                }
                            }
                        ],
                        "should": [
                            {
                                "match": {
                                    "content": {
                                        "query": query,
                                        "boost": 0.5,  # Lower weight for keyword match
                                    }
                                }
                            }
                        ]
                    }
                }
            }
            
            response = self.es.search(
                index=index,
                body=hybrid_query,
                size=k,
            )
            
            results = []
            for hit in response["hits"]["hits"]:
                results.append({
                    "id": hit["_id"],
                    "content": hit["_source"]["content"],
                    "metadata": hit["_source"].get("metadata", ""),
                    "doc_id": hit["_source"].get("doc_id", ""),
                    "chunk_index": hit["_source"].get("chunk_index", 0),
                    "score": hit["_score"],
                    "similarity": hit["_score"],
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {str(e)}")
            raise
    
    def search(
        self,
        query: str,
        k: int = Config.TOP_K,
        use_hybrid: bool = False,
    ) -> Tuple[List[Dict], str]:
        """
        Unified search method: embed query and retrieve relevant documents.
        
        Args:
            query (str): User query text
            k (int): Number of documents to retrieve
            use_hybrid (bool): Whether to use hybrid search or pure kNN
            
        Returns:
            Tuple[List[Dict], str]: Retrieved documents and original query
        """
        logger.info(f"Searching for: '{query}'")
        
        try:
            # Convert query to embedding
            query_embedding = self.embed_query(query)
            
            # Perform search
            if use_hybrid:
                results = self.hybrid_search(query, query_embedding, k)
            else:
                results = self.knn_search(query_embedding, k)
            
            # Log results
            logger.info(f"Retrieved {len(results)} documents")
            if results:
                logger.info(f"  Top match similarity: {results[0]['similarity']:.4f}")
            
            return results, query
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise
    
    def filter_by_similarity(
        self,
        results: List[Dict],
        threshold: float = Config.SIMILARITY_THRESHOLD,
    ) -> List[Dict]:
        """
        Filter search results by minimum similarity threshold.
        
        Args:
            results (List[Dict]): Search results with similarity scores
            threshold (float): Minimum similarity score (0-1 for cosine)
            
        Returns:
            List[Dict]: Filtered results above threshold
        """
        filtered = [r for r in results if r["similarity"] >= threshold]
        logger.info(f"Filtered {len(results)} results to {len(filtered)} above threshold {threshold}")
        return filtered
    
    def format_context(self, results: List[Dict]) -> str:
        """
        Format search results into context for LLM.
        
        Args:
            results (List[Dict]): Search results
            
        Returns:
            str: Formatted context string
        """
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Document {i}] ({result['metadata']} - Score: {result['similarity']:.3f})\n"
                f"{result['content']}\n"
            )
        
        return "\n".join(context_parts)


# Standalone function for quick search testing
def search_documents(query: str, k: int = Config.TOP_K) -> None:
    """
    Quick search function for testing.
    
    Args:
        query (str): Search query
        k (int): Number of results to show
    """
    try:
        searcher = SemanticSearcher()
        results, original_query = searcher.search(query, k=k)
        
        print(f"\n🔍 Search Results for: '{original_query}'")
        print("=" * 80)
        
        for i, result in enumerate(results, 1):
            print(f"\nResult {i} | Similarity: {result['similarity']:.4f}")
            print(f"Metadata: {result['metadata']}")
            print(f"Content: {result['content'][:200]}...")
        
    except Exception as e:
        logger.error(f"Search test failed: {str(e)}")
        exit(1)


if __name__ == "__main__":
    """
    Main entry point for search testing.
    """
    # Test queries
    test_queries = [
        "What is semantic search and embeddings?",
        "How does Elasticsearch handle vector data?",
        "Explain retrieval-augmented generation",
    ]
    
    for query in test_queries:
        search_documents(query, k=3)
        print("\n" + "=" * 80)
