"""
Vector Semantic Search Script for RAG Chatbot Demo

This script performs semantic search using k-nearest neighbor (kNN) search
and hybrid search on Elasticsearch dense vectors. It finds the most similar 
documents to a user query based on vector similarity and/or keyword matching.

Why Hybrid Search (kNN + BM25)?
=================================

Pure kNN Strengths & Weaknesses:
================================
✓ Strengths:
  - Understands semantic meaning and context
  - Finds documents about concepts even without exact keywords
  - Example: Query "car" finds documents about "automobile"
  
✗ Weaknesses:
  - May miss documents with exact keywords
  - Example: Query "Python programming" ignores docs with exact phrase
  - Technical terms less effective without semantic pre-training

BM25 (Keyword Search) Strengths & Weaknesses:
===========================================
✓ Strengths:
  - Excellent for exact keyword matching
  - Fast and efficient for common terms
  - Example: Query "Python" finds all docs mentioning Python
  - Works well for specific named entities and acronyms
  
✗ Weaknesses:
  - No semantic understanding
  - Synonyms require exact keyword match
  - Example: Query "large language model" misses docs about "LLM"

Hybrid Search Solution:
=======================
Combines both methods for superior retrieval:
1. kNN search → Get semantically similar documents
2. BM25 search → Get keyword-matching documents
3. Combine scores → Rank by both relevance signals
4. Return merged results → Best of both worlds

Score Combination Strategy:
- Normalize both scores to 0-1 range
- Weight by importance (e.g., 70% vector, 30% keyword)
- Re-rank combined results by combined score
- Deduplication: If same doc in both, take better score

Example Hybrid Benefits:
========================
Query: "What are transformers in neural networks?"

Pure kNN:
- Finds docs about transformer architecture
- Might miss acronym "BERT" unless semantically similar
- Result: 80% relevant (semantic match only)

Pure BM25:
- Finds docs with exact words "transformers", "neural", "networks"
- Might include irrelevant results (e.g., "electrical transformers")
- Result: 70% relevant (keyword noise)

Hybrid Search:
- Finds transformer neural network docs (from kNN)
- Confirms with exact keywords (from BM25)
- Filters out electrical transformers (low kNN score)
- Result: 95% relevant (combined signal)

When to Use Each Mode:
=====================
Pure kNN (Semantic):
  - General knowledge questions
  - Conceptual topics
  - When synonyms matter
  - Soft/fuzzy matching needed

Pure BM25 (Keyword):
  - Technical queries with specific terms
  - Searching for exact phrases
  - Named entity searches (person, place, product)
  - When precision over recall is needed

Hybrid (Best of Both):
  - Most general queries
  - Mixed semantic + keyword searches
  - When you want safety margin
  - Production systems where recall matters

How kNN (k-Nearest Neighbor) Search Works:
=============================================

1. WHAT IS kNN?
   - Finds the K closest vectors to a query vector in embedding space
   - "Closest" = highest cosine similarity (not Euclidean distance)
   - Example: Find 5 most similar documents to user question

2. WHY BETTER THAN KEYWORD SEARCH?
   - Keyword search: Looks for exact matching words
     Query: "What is AI?"
     Miss: Document saying "Artificial Intelligence" instead of "AI"
   
   - Semantic search (kNN): Finds conceptually similar documents
     Query embedding: [0.234, -0.123, ..., 0.891]
     Database: Compares to 1000s of document embeddings
     Result: Finds documents about "AI" even if word never appears
   
3. EFFICIENCY WITH DENSE VECTORS:
   - Without indexing: Compare query to every document (brute force)
     1M documents = 1M comparisons (slow!)
   
   - With kNN indexing: Organized vector space structure
     Elasticsearch builds index from vectors
     Uses efficient algorithms (HNSW - Hierarchical Navigable Small World)
     1M documents = ~100-200 comparisons (100x faster!)

4. COSINE SIMILARITY:
   - Measures angle between two vectors (not distance)
   - Range: 0 to 1 (for unit vectors from embeddings)
   - 1.0 = identical meaning, 0.0 = orthogonal/different
   - Invariant to vector magnitude (cares about direction, not length)
   
   Example:
   --------
   Query vector: [1.0, 0.0]
   Doc1 vector:  [0.9, 0.1]  → similarity = 0.99 (very similar)
   Doc2 vector:  [0.1, 0.9]  → similarity = 0.10 (very different)
   Doc3 vector:  [0.5, 0.5]  → similarity = 0.71 (somewhat similar)

5. ELASTICSEARCH kNN QUERY:
   - Query structure:
     {
       "knn": {
         "field": "content_vector",      # vector field to search
         "query_vector": [...],          # query embedding
         "k": 5,                          # return top 5 results
         "num_candidates": 50             # search this many candidates first
       }
     }
   
   - num_candidates: Refinement parameter
     - Larger = more accurate but slower
     - Smaller = faster but potentially less relevant results
     - Rule of thumb: k * 10 to k * 50

6. WORKFLOW IN THIS SCRIPT:
   Step 1: User provides query string
   Step 2: Query → OpenAI embedding API → 1536-dim vector
   Step 3: Vector → Elasticsearch kNN query
   Step 4: Elasticsearch returns top-k similar documents
   Step 5: Parse results with similarity scores
   Step 6: Display results with content and source
"""

import os
import sys
import logging
from typing import List, Dict, Tuple, Optional
from elasticsearch import Elasticsearch
from elasticsearch.exceptions import ConnectionError as ESConnectionError, NotFoundError
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EmbeddingClient:
    """Generates query embeddings using OpenAI API."""
    
    def __init__(self):
        """Initialize OpenAI client."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OPENAI_API_KEY not found in environment")
            sys.exit(1)
        
        self.client = OpenAI(api_key=api_key)
        self.model = "text-embedding-3-small"
    
    def embed_query(self, query: str) -> List[float]:
        """
        Convert query string to embedding vector.
        
        Uses OpenAI's text-embedding-3-small model which produces
        1536-dimensional vectors optimized for semantic search.
        
        Args:
            query (str): User search query
            
        Returns:
            List[float]: 1536-dimensional embedding vector
            
        Raises:
            Exception: If API call fails
        """
        try:
            logger.debug(f"Embedding query: {query}")
            
            response = self.client.embeddings.create(
                input=query,
                model=self.model
            )
            
            embedding = response.data[0].embedding
            logger.info(f"Generated embedding for query ({len(embedding)} dimensions)")
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise


class ElasticsearchSearcher:
    """Performs kNN vector search on Elasticsearch."""
    
    def __init__(self, index_name: str = "rag_chatbot_demo"):
        """
        Initialize Elasticsearch connection.
        
        Args:
            index_name (str): Name of Elasticsearch index to search
        """
        # Read configuration from environment
        es_host = os.getenv("ELASTICSEARCH_HOST", "localhost")
        es_port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
        es_user = os.getenv("ELASTICSEARCH_USER", "elastic")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
        es_use_ssl = os.getenv("ELASTICSEARCH_USE_SSL", "False").lower() == "true"
        
        # Construct URL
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
            sys.exit(1)
        
        self.index_name = index_name
    
    def knn_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        num_candidates: Optional[int] = None
    ) -> List[Dict]:
        """
        Perform k-nearest neighbor vector search.
        
        This is the core semantic search method. It finds the k most similar
        documents to the query based on cosine similarity of embeddings.
        
        kNN Search Process:
        1. Takes query embedding (query vector)
        2. Compares to all indexed document embeddings
        3. Calculates cosine similarity for each pair
        4. Returns top-k results sorted by similarity (descending)
        
        The num_candidates parameter controls efficiency:
        - First pass: Find num_candidates closest vectors (fast approximate)
        - Second pass: Refine to top-k for accuracy (slower but accurate)
        
        Args:
            query_embedding (List[float]): Query vector (1536 dims)
            k (int): Number of results to return (default: 5)
            num_candidates (int, optional): Number of candidate matches to evaluate.
                Default: k * 10. Larger = more accurate but slower.
                Example: k=5, num_candidates=50 evaluates 50 docs to find best 5
        
        Returns:
            List[Dict]: List of matching documents with:
                - _id: Document ID
                - _score: Cosine similarity score (0-1)
                - content: Document text
                - source: Document source identifier
                
        Raises:
            Exception: If search fails
        """
        # Default num_candidates to k * 10 if not specified
        if num_candidates is None:
            num_candidates = min(k * 10, 1000)  # Cap at 1000 for efficiency
        
        try:
            # Construct kNN query
            # This tells Elasticsearch to:
            # 1. Use the dense_vector field "content_vector"
            # 2. Compare with our query_embedding
            # 3. Return top k results
            # 4. Consider num_candidates for refinement
            query_body = {
                "knn": {
                    "field": "content_vector",
                    "query_vector": query_embedding,
                    "k": k,
                    "num_candidates": num_candidates
                }
            }
            
            logger.debug(f"Executing kNN search: k={k}, num_candidates={num_candidates}")
            
            # Execute search
            response = self.client.search(
                index=self.index_name,
                body=query_body,
                size=k
            )
            
            # Parse results
            results = []
            for hit in response["hits"]["hits"]:
                result = {
                    "id": hit.get("_id"),
                    "score": hit.get("_score", 0.0),
                    "content": hit["_source"].get("content", ""),
                    "source": hit["_source"].get("source", "unknown"),
                    "similarity": hit.get("_score", 0.0)  # Alias for clarity
                }
                results.append(result)
            
            logger.info(f"Found {len(results)} results")
            return results
            
        except NotFoundError:
            logger.error(f"Index '{self.index_name}' not found")
            logger.error("Make sure to run create_index.py and ingest.py first")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Error performing kNN search: {str(e)}")
            raise
    
    def hybrid_search(
        self,
        query: str,
        query_embedding: List[float],
        k: int = 5,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> List[Dict]:
        """
        Perform hybrid search combining kNN and BM25 keyword matching.
        
        Hybrid search uses both semantic and keyword signals for better retrieval:
        
        1. VECTOR SEARCH (70%): kNN with cosine similarity
           - Finds semantically similar documents
           - Understands meaning and context
           - Example: Query "autonomous vehicle" finds docs about "self-driving car"
        
        2. KEYWORD SEARCH (30%): BM25 text matching
           - Matches exact words and phrases
           - Boosts documents with query terms
           - Example: Query "Python" ensures Python-specific docs rank high
        
        3. SCORE COMBINATION:
           - Normalize both scores to 0-1 range
           - Combine: combined_score = (vector_score * 0.7) + (bm25_score * 0.3)
           - Re-rank by combined score
           - Remove duplicates, keeping higher score
        
        Args:
            query (str): User search query (for BM25 keyword search)
            query_embedding (List[float]): Query embedding vector (for kNN)
            k (int): Number of results to return (default: 5)
            vector_weight (float): Weight for kNN scores (0-1, default: 0.7)
            keyword_weight (float): Weight for BM25 scores (0-1, default: 0.3)
                Note: weights should sum to 1.0 for proper normalization
        
        Returns:
            List[Dict]: List of documents with combined scores:
                - content: Document text
                - source: Document source identifier
                - vector_score: Normalized kNN similarity (0-1)
                - keyword_score: Normalized BM25 score (0-1)
                - combined_score: Weighted combination (0-1)
                - search_method: Which search found it ("vector", "keyword", "both")
        """
        try:
            logger.info(f"Executing hybrid search: vector_weight={vector_weight}, keyword_weight={keyword_weight}")
            
            num_candidates = min(k * 10, 1000)
            
            # STEP 1: Perform kNN vector search
            logger.debug("Step 1: Executing kNN vector search")
            vector_query = {
                "knn": {
                    "field": "content_vector",
                    "query_vector": query_embedding,
                    "k": k,
                    "num_candidates": num_candidates
                }
            }
            
            vector_results = self.client.search(
                index=self.index_name,
                body=vector_query,
                size=k
            )
            
            # Parse vector search results
            vector_docs = {}
            max_vector_score = 0
            for hit in vector_results["hits"]["hits"]:
                doc_id = hit.get("_id")
                score = hit.get("_score", 0.0)
                max_vector_score = max(max_vector_score, score)
                vector_docs[doc_id] = {
                    "content": hit["_source"].get("content", ""),
                    "source": hit["_source"].get("source", "unknown"),
                    "vector_score": score,
                    "search_method": "vector"
                }
            
            # STEP 2: Perform BM25 keyword search
            logger.debug("Step 2: Executing BM25 keyword search")
            keyword_query = {
                "query": {
                    "match": {
                        "content": {
                            "query": query,
                            "fuzz_transpositions": True,  # Allow typos
                            "operator": "or"  # Any term matches
                        }
                    }
                }
            }
            
            keyword_results = self.client.search(
                index=self.index_name,
                body=keyword_query,
                size=k
            )
            
            # Parse keyword search results
            keyword_docs = {}
            max_keyword_score = 0
            for hit in keyword_results["hits"]["hits"]:
                doc_id = hit.get("_id")
                score = hit.get("_score", 0.0)
                max_keyword_score = max(max_keyword_score, score)
                keyword_docs[doc_id] = {
                    "content": hit["_source"].get("content", ""),
                    "source": hit["_source"].get("source", "unknown"),
                    "keyword_score": score,
                    "search_method": "keyword"
                }
            
            # STEP 3: Merge and combine scores
            logger.debug("Step 3: Merging and combining scores")
            merged_docs = {}
            
            # Add all documents from both searches
            for doc_id, doc_data in vector_docs.items():
                if doc_id not in merged_docs:
                    merged_docs[doc_id] = doc_data.copy()
                else:
                    # Update with vector information
                    merged_docs[doc_id]["vector_score"] = doc_data["vector_score"]
                    merged_docs[doc_id]["search_method"] = "both"
            
            for doc_id, doc_data in keyword_docs.items():
                if doc_id not in merged_docs:
                    merged_docs[doc_id] = doc_data.copy()
                else:
                    # Update with keyword information
                    merged_docs[doc_id]["keyword_score"] = doc_data["keyword_score"]
                    merged_docs[doc_id]["search_method"] = "both"
            
            # STEP 4: Normalize and combine scores
            logger.debug("Step 4: Normalizing and combining scores")
            for doc_id in merged_docs:
                # Normalize vector score (0-1)
                normalized_vector = 0.0
                if max_vector_score > 0:
                    vector_score = merged_docs[doc_id].get("vector_score", 0.0)
                    normalized_vector = vector_score / max_vector_score
                merged_docs[doc_id]["vector_score_normalized"] = normalized_vector
                
                # Normalize keyword score (0-1)
                normalized_keyword = 0.0
                if max_keyword_score > 0:
                    keyword_score = merged_docs[doc_id].get("keyword_score", 0.0)
                    normalized_keyword = keyword_score / max_keyword_score
                merged_docs[doc_id]["keyword_score_normalized"] = normalized_keyword
                
                # Combine scores with weights
                combined = (normalized_vector * vector_weight) + (normalized_keyword * keyword_weight)
                merged_docs[doc_id]["combined_score"] = combined
            
            # STEP 5: Sort by combined score and return top-k
            results = list(merged_docs.values())
            results.sort(key=lambda x: x["combined_score"], reverse=True)
            results = results[:k]
            
            # Add similarity field as alias for combined_score
            for result in results:
                result["similarity"] = result["combined_score"]
            
            logger.info(f"Hybrid search found {len(results)} documents")
            return results
            
        except NotFoundError:
            logger.error(f"Index '{self.index_name}' not found")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Error performing hybrid search: {str(e)}")
            raise
    
    def search(
        self,
        query: str,
        query_embedding: List[float],
        k: int = 5,
        use_hybrid: bool = True
    ) -> List[Dict]:
        """
        Unified search method using kNN or hybrid search.
        
        Args:
            query (str): User search query
            query_embedding (List[float]): Query embedding vector
            k (int): Number of results to return
            use_hybrid (bool): Whether to use hybrid search (default: True)
                If False, uses pure kNN semantic search
        
        Returns:
            List[Dict]: Matching documents sorted by relevance
        """
        if use_hybrid:
            return self.hybrid_search(query, query_embedding, k=k)
        else:
            return self.knn_search(query_embedding, k=k)


def format_results(
    query: str,
    results: List[Dict],
    use_hybrid: bool = False,
    show_vector: bool = False
) -> str:
    """
    Format search results for display.
    
    Args:
        query (str): Original query string
        results (List[Dict]): Search results
        use_hybrid (bool): Whether hybrid search was used
        show_vector (bool): Whether to show detailed score breakdown
        
    Returns:
        str: Formatted results string
    """
    output = []
    output.append(f"\n{'='*70}")
    output.append(f"Query: {query}")
    search_mode = "Hybrid (kNN + BM25)" if use_hybrid else "Pure kNN (Semantic)"
    output.append(f"Search Mode: {search_mode}")
    output.append(f"{'='*70}\n")
    
    if not results:
        output.append("No results found.")
        return "\n".join(output)
    
    output.append(f"Found {len(results)} results:\n")
    
    for idx, result in enumerate(results, 1):
        output.append(f"[Result {idx}]")
        output.append(f"Source: {result['source']}")
        
        if use_hybrid and show_vector:
            # Show detailed score breakdown for hybrid search
            vector_score = result.get("vector_score_normalized", 0.0)
            keyword_score = result.get("keyword_score_normalized", 0.0)
            combined = result.get("combined_score", 0.0)
            output.append(f"Vector Score (Semantic): {vector_score:.4f}")
            output.append(f"Keyword Score (BM25):   {keyword_score:.4f}")
            output.append(f"Combined Score:         {combined:.4f}")
        else:
            # Show similarity score
            similarity = result.get("similarity", result.get("score", 0.0))
            score_label = "Hybrid Score" if use_hybrid else "Similarity (cosine)"
            output.append(f"{score_label}: {similarity:.4f}")
        
        # Show search method for hybrid results
        if use_hybrid and "search_method" in result:
            method = result["search_method"]
            if method == "both":
                output.append(f"Found by: Vector + Keyword search (both matched)")
            elif method == "vector":
                output.append(f"Found by: Vector search (semantic match)")
            else:
                output.append(f"Found by: Keyword search (exact term match)")
        
        content_preview = result['content'][:150]
        if len(result['content']) > 150:
            content_preview += "..."
        output.append(f"Content preview: {content_preview}")
        output.append("")
    
    return "\n".join(output)


def search_documents(query: str, k: int = 5, use_hybrid: bool = True) -> None:
    """
    Execute a complete search: embed query and perform search.
    
    This is the main function that ties everything together:
    1. Take user query
    2. Convert to embedding via OpenAI
    3. Search Elasticsearch using hybrid or pure kNN
    4. Display results
    
    Args:
        query (str): User search query
        k (int): Number of results to return
        use_hybrid (bool): Whether to use hybrid search (default: True)
    """
    try:
        logger.info(f"Processing query: {query} (hybrid={use_hybrid})")
        
        # Step 1: Create embedding client and embed query
        print("\n[1/3] Generating query embedding...")
        embedder = EmbeddingClient()
        query_embedding = embedder.embed_query(query)
        
        # Step 2: Create search client and perform search
        search_mode = "hybrid search" if use_hybrid else "kNN vector search"
        print(f"[2/3] Performing {search_mode}...")
        searcher = ElasticsearchSearcher()
        results = searcher.search(query, query_embedding, k=k, use_hybrid=use_hybrid)
        
        # Step 3: Format and display results
        print("[3/3] Formatting results...")
        formatted = format_results(query, results, use_hybrid=use_hybrid, show_vector=True)
        print(formatted)
        
        # Print detailed explanation
        if use_hybrid:
            print("Hybrid Search Explanation for These Results:")
            print("-" * 70)
            print("✓ Combines semantic understanding (kNN) with keyword matching (BM25)")
            print("✓ Vector search found similar concepts")
            print("✓ Keyword search confirmed exact terms")
            print("✓ Combined scores balance both signals")
            if results:
                print(f"\nTop result score breakdown:")
                r = results[0]
                v = r.get("vector_score_normalized", 0.0)
                bm = r.get("keyword_score_normalized", 0.0)
                print(f"  - Vector (semantic):   {v:.3f} × 70% = {v*0.7:.3f}")
                print(f"  - Keyword (BM25):      {bm:.3f} × 30% = {bm*0.3:.3f}")
                print(f"  - Combined score:      {r.get('combined_score', 0.0):.3f}")
        else:
            print("kNN Vector Search Explanation for These Results:")
            print("-" * 70)
            print(f"• Query converted to embedding vector (1536 dimensions)")
            print(f"• Elasticsearch compared query vector to {k} most similar documents")
            print(f"• Similarity scores show cosine similarity (0-1 range)")
            if results:
                print(f"• Top result similarity: {results[0]['similarity']:.4f}")
                print(f"  0.9+  = Very similar meaning")
                print(f"  0.7-0.9 = Related content")
                print(f"  0.5-0.7 = Some relevance")
                print(f"  <0.5 = Weak relevance")
        
    except KeyboardInterrupt:
        print("\nSearch cancelled by user")
    except Exception as e:
        logger.error(f"Search failed: {str(e)}")
        sys.exit(1)


def interactive_search() -> None:
    """
    Interactive search mode: repeatedly prompt for queries until user exits.
    """
    print("\n" + "="*70)
    print("RAG Chatbot - Semantic & Hybrid Search")
    print("="*70)
    print("\nSearch Modes:")
    print("  • Hybrid (kNN + BM25): Combines semantic + keyword matching")
    print("  • Pure kNN: Semantic similarity only (default)")
    print("\nCommands:")
    print("  - Type your query to search (uses current mode)")
    print("  - Type 'mode' to switch search mode")
    print("  - Type 'quit' to exit")
    print("  - Type 'help' for more information")
    print()
    
    use_hybrid = True  # Default to hybrid
    current_mode = "Hybrid"
    
    try:
        while True:
            prompt = f"\nSearch query ({current_mode}): "
            user_input = input(prompt).strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "quit":
                print("Goodbye!")
                break
            
            if user_input.lower() == "mode":
                use_hybrid = not use_hybrid
                current_mode = "Hybrid" if use_hybrid else "Pure kNN"
                print(f"\n✓ Switched to {current_mode} search mode")
                if use_hybrid:
                    print("  This mode combines:")
                    print("  • kNN semantic search (70%) - finds conceptually similar docs")
                    print("  • BM25 keyword search (30%) - finds exact term matches")
                else:
                    print("  This mode uses:")
                    print("  • Pure kNN semantic search - finds conceptually similar docs")
                continue
            
            if user_input.lower() == "help":
                print("\nSearch Modes Help:")
                print("-" * 70)
                print("\nHYBRID SEARCH (Recommended):")
                print("  Combines two complementary signals:")
                print("  1. kNN Vector Search (70%)")
                print("     - Finds semantically similar documents")
                print("     - Understands meaning and context")
                print("     - Example: 'LLM' finds 'large language model' docs")
                print()
                print("  2. BM25 Keyword Search (30%)")
                print("     - Matches exact words and phrases")
                print("     - Boosts documents with query terms")
                print("     - Example: 'Python' finds all Python-related docs")
                print()
                print("  Result: Best of both worlds - semantic understanding")
                print("          with keyword precision")
                print()
                print("PURE kNN SEARCH:")
                print("  Semantic similarity only")
                print("  Best for:")
                print("  - Conceptual/soft searches")
                print("  - When synonyms matter")
                print("  - Questions about general knowledge")
                print()
                print("Similarity Score Interpretation:")
                print("  0.95-1.0 = Virtually identical meaning")
                print("  0.85-0.95 = Very similar concepts")
                print("  0.70-0.85 = Related topics")
                print("  0.50-0.70 = Somewhat relevant")
                print("  <0.50 = Weak or no relevance")
                print()
                print("Type 'mode' to switch between search modes")
                continue
            
            # Perform search
            search_documents(user_input, k=5, use_hybrid=use_hybrid)
            
    except KeyboardInterrupt:
        print("\n\nGoodbye!")


def main():
    """Main entry point."""
    print("="*70)
    print("RAG Chatbot - Semantic & Hybrid Search")
    print("="*70)
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        # Check for mode flag
        use_hybrid = True  # Default to hybrid
        query_terms = []
        
        for arg in sys.argv[1:]:
            if arg == "--pure-knn":
                use_hybrid = False
            elif arg == "--hybrid":
                use_hybrid = True
            else:
                query_terms.append(arg)
        
        if query_terms:
            # Direct query provided as argument
            query = " ".join(query_terms)
            search_documents(query, k=5, use_hybrid=use_hybrid)
        else:
            print("\nUsage:")
            print("  python search.py \"your query\"              # Hybrid search (default)")
            print("  python search.py --hybrid \"query\"          # Explicit hybrid search")
            print("  python search.py --pure-knn \"query\"        # Pure kNN semantic search")
            print("  python search.py                             # Interactive mode")
    else:
        # Interactive mode
        interactive_search()


if __name__ == "__main__":
    main()
