"""
RAG (Retrieval-Augmented Generation) Chat Engine for RAG Chatbot Demo

This script implements the complete RAG flow:
1. Convert user query to embedding
2. Retrieve relevant documents using kNN search
3. Build context from retrieved documents
4. Generate grounded answer using LLM with context

What is RAG (Retrieval-Augmented Generation)?
==============================================

Problem with Standard LLMs:
- GPT-4 trained on data up to April 2024
- Cannot access real-time information
- May produce hallucinations (confident but wrong answers)
- No way to cite sources or verify claims
- Cannot use proprietary/private documents

RAG Solution:
- Retrieve relevant information first
- Then generate answer based on retrieved context
- LLM becomes a "grounded" system (answers only from context)
- Reduces hallucinations significantly
- Provides source citations
- Works with private documents
- Can update knowledge without retraining LLM

RAG Workflow:
=============
User Query
    ↓
[Vector Search] Find relevant documents from knowledge base
    ↓
[Context Building] Format retrieved docs as context
    ↓
[Prompt Construction] Combine: system prompt + context + query
    ↓
[LLM Generation] GPT-4o-mini generates answer using context
    ↓
[Grounded Response] Answer references specific documents

Example RAG Flow:
=================

QUERY: "What are the most popular machine learning frameworks?"

STEP 1 - RETRIEVAL:
  Vector search finds these relevant documents:
  - Doc 1: "PyTorch is a popular ML framework..."
  - Doc 2: "TensorFlow dominates in production environments..."
  - Doc 3: "Scikit-learn is used for traditional ML..."

STEP 2 - CONTEXT BUILDING:
  Context string with retrieved documents:
  Document 1: PyTorch is a popular ML framework...
  Document 2: TensorFlow dominates in production...
  Document 3: Scikit-learn is used for traditional ML...

STEP 3 - LLM GENERATION:
  System Prompt: "Answer ONLY using provided context"
  User Query: "What are the most popular ML frameworks?"
  Context: [above]
  
  GPT response: "Based on the provided documents, the popular
  frameworks are PyTorch, TensorFlow, and Scikit-learn..."

STEP 4 - GROUNDED RESPONSE:
  ✓ Answer is grounded in actual documents
  ✓ Can cite which document supports each claim
  ✓ No hallucinations (only answers from context)
  ✓ User can verify sources

Why RAG Works Well:
===================
1. ACCURACY: Only uses real information from documents
2. TRANSPARENCY: Can trace answer to source documents
3. CONTROL: Answer stays within domain of knowledge base
4. PRIVACY: Works with proprietary/confidential data
5. FRESHNESS: Update documents without retraining model
6. COST: Use smaller models (gpt-4o-mini vs gpt-4)

System Prompt Strategy:
=======================
"Answer ONLY using provided context" ensures:
- LLM doesn't use pre-training knowledge
- Forces reliance on retrieved documents
- Prevents hallucinations
- Makes answer verifiable and traceable
- All claims connected to sources

This script implements the complete RAG pipeline.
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


class VectorSearcher:
    """Performs vector search on Elasticsearch."""
    
    def __init__(self, index_name: str = "rag_chatbot_demo"):
        """Initialize Elasticsearch searcher."""
        es_host = os.getenv("ELASTICSEARCH_HOST", "localhost")
        es_port = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
        es_user = os.getenv("ELASTICSEARCH_USER", "elastic")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD", "changeme")
        es_use_ssl = os.getenv("ELASTICSEARCH_USE_SSL", "False").lower() == "true"
        
        protocol = "https" if es_use_ssl else "http"
        es_url = f"{protocol}://{es_host}:{es_port}"
        
        try:
            self.client = Elasticsearch(
                hosts=[es_url],
                basic_auth=(es_user, es_password),
                verify_certs=False,
                ssl_show_warn=False
            )
            self.client.info()
            logger.info(f"Connected to Elasticsearch at {es_url}")
            
        except ESConnectionError as e:
            logger.error(f"Failed to connect to Elasticsearch: {str(e)}")
            sys.exit(1)
        
        self.index_name = index_name
    
    def search(
        self,
        query_embedding: List[float],
        k: int = 5
    ) -> List[Dict]:
        """
        Perform kNN search on vector field.
        
        Args:
            query_embedding (List[float]): Query embedding vector
            k (int): Number of results to return
            
        Returns:
            List[Dict]: Matching documents with content and source
        """
        try:
            query_body = {
                "knn": {
                    "field": "content_vector",
                    "query_vector": query_embedding,
                    "k": k,
                    "num_candidates": min(k * 10, 1000)
                }
            }
            
            response = self.client.search(
                index=self.index_name,
                body=query_body,
                size=k
            )
            
            results = []
            for hit in response["hits"]["hits"]:
                results.append({
                    "content": hit["_source"].get("content", ""),
                    "source": hit["_source"].get("source", "unknown"),
                    "score": hit.get("_score", 0.0)
                })
            
            logger.info(f"Found {len(results)} documents for context")
            return results
            
        except NotFoundError:
            logger.error(f"Index '{self.index_name}' not found")
            logger.error("Make sure to run create_index.py and ingest.py first")
            sys.exit(1)
        except Exception as e:
            logger.error(f"Error performing search: {str(e)}")
            raise


class ContextBuilder:
    """Builds context string from search results."""
    
    @staticmethod
    def build_context(results: List[Dict]) -> str:
        """
        Format search results as context for LLM.
        
        Combines multiple document snippets into a single context string
        that the LLM will use to generate its answer.
        
        Each document is clearly labeled with its source and order,
        making it easy for the LLM to reference specific documents
        in its response.
        
        Args:
            results (List[Dict]): Search results with content and source
            
        Returns:
            str: Formatted context string
        """
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        context_parts.append("RELEVANT DOCUMENTS:")
        context_parts.append("-" * 70)
        
        for idx, result in enumerate(results, 1):
            # Format each document with source and content
            doc_header = f"[Document {idx}] Source: {result['source']}"
            context_parts.append(doc_header)
            context_parts.append(f"Content:\n{result['content']}")
            context_parts.append("-" * 70)
        
        return "\n".join(context_parts)


class RAGChatEngine:
    """
    Complete RAG (Retrieval-Augmented Generation) chat engine.
    
    Orchestrates the RAG pipeline:
    1. Convert user query to embedding
    2. Retrieve relevant documents (kNN search)
    3. Build context from documents
    4. Generate answer using LLM with context
    5. Return grounded response
    """
    
    def __init__(self):
        """Initialize RAG components."""
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OPENAI_API_KEY not found in environment")
            sys.exit(1)
        
        self.openai_client = OpenAI(api_key=api_key)
        self.embedding_model = "text-embedding-3-small"
        self.chat_model = "gpt-4o-mini"
        
        # Initialize search
        self.searcher = VectorSearcher()
        self.context_builder = ContextBuilder()
        
        logger.info(f"Initialized RAG engine with {self.chat_model}")
    
    def embed_query(self, query: str) -> List[float]:
        """
        Convert query string to embedding vector.
        
        Args:
            query (str): User query
            
        Returns:
            List[float]: Query embedding vector
        """
        try:
            logger.debug(f"Embedding query: {query}")
            
            response = self.openai_client.embeddings.create(
                input=query,
                model=self.embedding_model
            )
            
            return response.data[0].embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    def retrieve_context(
        self,
        query_embedding: List[float],
        k: int = 5
    ) -> Tuple[str, List[Dict]]:
        """
        Retrieve relevant documents and build context.
        
        This is the RETRIEVAL phase of RAG:
        - Use embedding to search vector database
        - Get top-k most similar documents
        - Format as context string for LLM
        
        Args:
            query_embedding (List[float]): Query vector
            k (int): Number of documents to retrieve
            
        Returns:
            Tuple[str, List[Dict]]: Context string and raw results
        """
        logger.info("RETRIEVAL PHASE: Searching for relevant documents...")
        
        # Perform kNN search
        results = self.searcher.search(query_embedding, k=k)
        
        # Build context from results
        context = self.context_builder.build_context(results)
        
        logger.info(f"Retrieved {len(results)} documents for context")
        return context, results
    
    def generate_answer(
        self,
        query: str,
        context: str,
        temperature: float = 0.7
    ) -> str:
        """
        Generate grounded answer using LLM with context.
        
        This is the GENERATION phase of RAG:
        - Use system prompt to enforce grounding
        - Provide retrieved context as supporting information
        - LLM generates answer based ONLY on context
        - Result is verifiable and traceable to sources
        
        System Prompt Strategy:
        "Answer ONLY using provided context" ensures:
        - LLM doesn't use pre-training knowledge
        - Answer is grounded in actual documents
        - Prevents hallucinations
        - Every claim can be traced to a source
        
        Args:
            query (str): User question
            context (str): Retrieved document context
            temperature (float): LLM creativity (0-2, default 0.7)
                - 0 = deterministic, precise
                - 0.7 = balanced
                - 2 = creative, more varied
        
        Returns:
            str: Generated answer grounded in context
        """
        logger.info("GENERATION PHASE: Generating answer with LLM...")
        
        # System prompt: enforce grounding in context
        system_prompt = """You are a helpful assistant that answers questions 
ONLY using the provided documents. 

IMPORTANT RULES:
1. Only answer based on information in the provided documents
2. If the answer is not in the documents, say "I cannot find this information in the provided documents"
3. Always cite which document your answer comes from
4. Be concise and direct
5. Do not use any outside knowledge or training data

Your answers must be grounded and verifiable."""
        
        try:
            # Build messages for chat API
            messages = [
                {
                    "role": "user",
                    "content": f"""CONTEXT:\n{context}\n\nQUESTION: {query}"""
                }
            ]
            
            # Call GPT-4o-mini with context
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                system=system_prompt,
                temperature=temperature,
                max_tokens=500
            )
            
            answer = response.choices[0].message.content
            logger.info("Generated answer successfully")
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            raise
    
    def chat(
        self,
        query: str,
        k: int = 5,
        temperature: float = 0.7,
        verbose: bool = True
    ) -> Dict:
        """
        Complete RAG pipeline: retrieve and generate.
        
        This orchestrates the full RAG flow:
        
        1. EMBEDDING: Convert query to vector
           query → OpenAI embedding API → 1536-dim vector
        
        2. RETRIEVAL: Find relevant documents
           query vector → Elasticsearch kNN → top-k documents
        
        3. CONTEXT BUILDING: Format documents
           raw documents → structured context string
        
        4. GENERATION: Create grounded answer
           context + query → GPT-4o-mini → answer
        
        5. RETURN: Package result
           answer + sources → user response
        
        Args:
            query (str): User question
            k (int): Number of documents to retrieve (default: 5)
            temperature (float): LLM creativity parameter (default: 0.7)
            verbose (bool): Print progress updates (default: True)
            
        Returns:
            Dict: Response with answer and metadata:
                - answer: Generated response
                - query: Original question
                - sources: Retrieved documents used
                - num_sources: Count of source documents
        """
        if verbose:
            print()
            print("="*70)
            print("RAG Chat Engine Processing Query")
            print("="*70)
            print()
        
        try:
            # STEP 1: EMBEDDING
            if verbose:
                print(f"[1/4] Embedding query...")
            query_embedding = self.embed_query(query)
            if verbose:
                print(f"      Generated 1536-dimensional embedding\n")
            
            # STEP 2: RETRIEVAL
            if verbose:
                print(f"[2/4] Retrieving relevant documents...")
            context, source_docs = self.retrieve_context(query_embedding, k=k)
            if verbose:
                print(f"      Found {len(source_docs)} relevant documents\n")
            
            # STEP 3: GENERATION
            if verbose:
                print(f"[3/4] Generating answer with context...")
            answer = self.generate_answer(query, context, temperature=temperature)
            if verbose:
                print(f"      Answer generated\n")
            
            # STEP 4: PACKAGE RESPONSE
            if verbose:
                print(f"[4/4] Packaging response...")
            response = {
                "answer": answer,
                "query": query,
                "sources": [
                    {
                        "content": doc["content"][:200] + "...",
                        "source": doc["source"],
                        "relevance": doc["score"]
                    }
                    for doc in source_docs
                ],
                "num_sources": len(source_docs)
            }
            
            if verbose:
                print("      Complete!\n")
            
            return response
            
        except KeyboardInterrupt:
            logger.warning("Chat interrupted by user")
            raise
        except Exception as e:
            logger.error(f"RAG pipeline failed: {str(e)}")
            raise


def format_response(response: Dict) -> str:
    """Format RAG response for display."""
    output = []
    output.append("\n" + "="*70)
    output.append("ANSWER")
    output.append("="*70)
    output.append(response["answer"])
    output.append("\n" + "="*70)
    output.append("SOURCES USED")
    output.append("="*70)
    
    for idx, source in enumerate(response["sources"], 1):
        output.append(f"\n[Source {idx}] {source['source']}")
        output.append(f"Relevance: {source['relevance']:.3f}")
        output.append(f"Content: {source['content']}")
    
    output.append("\n" + "="*70)
    return "\n".join(output)


def interactive_chat() -> None:
    """Interactive RAG chat mode."""
    print("\n" + "="*70)
    print("RAG (Retrieval-Augmented Generation) Chatbot")
    print("="*70)
    print("\nHow it works:")
    print("1. Your question is converted to an embedding vector")
    print("2. Elasticsearch retrieves relevant documents")
    print("3. Context is built from retrieved documents")
    print("4. GPT-4o-mini generates answer using ONLY context")
    print("5. Answer is grounded and traceable to sources")
    print("\nCommands:")
    print("  Type your question to get a grounded answer")
    print("  Type 'quit' to exit")
    print("  Type 'help' for more information")
    print("="*70)
    
    try:
        engine = RAGChatEngine()
        
        while True:
            user_input = input("\nPrompt: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "quit":
                print("Goodbye!")
                break
            
            if user_input.lower() == "help":
                print("\nRAG (Retrieval-Augmented Generation) Explained:")
                print("-" * 70)
                print("RAG combines document retrieval with language generation:")
                print()
                print("• Standard LLM: Uses training data (may hallucinate)")
                print("• RAG System: Uses your documents (grounded and accurate)")
                print()
                print("Process:")
                print("  1. Query → Embedding vector")
                print("  2. Vector → Find similar documents (kNN search)")
                print("  3. Documents → Build context")
                print("  4. Context + Query → GPT generates answer")
                print()
                print("Benefits:")
                print("  ✓ Answers grounded in actual documents")
                print("  ✓ Can cite source documents")
                print("  ✓ Works with private/proprietary documents")
                print("  ✓ Reduces hallucinations")
                print("  ✓ Use cheaper models with better accuracy")
                print()
                continue
            
            # Process query through RAG pipeline
            try:
                response = engine.chat(user_input, k=5, verbose=True)
                print(format_response(response))
                
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}")
                print(f"Error: {str(e)}")
    
    except KeyboardInterrupt:
        print("\n\nGoodbye!")


def main():
    """Main entry point."""
    if len(sys.argv) > 1:
        # Direct query mode
        query = " ".join(sys.argv[1:])
        try:
            engine = RAGChatEngine()
            response = engine.chat(query, k=5, verbose=True)
            print(format_response(response))
        except Exception as e:
            logger.error(f"Error: {str(e)}")
            sys.exit(1)
    else:
        # Interactive mode
        interactive_chat()


if __name__ == "__main__":
    main()
