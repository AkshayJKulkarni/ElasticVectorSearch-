"""
RAG (Retrieval-Augmented Generation) Chat Engine.

This module combines semantic search with LLM generation to create
a grounded chatbot that answers questions based on retrieval documents.
"""

import logging
from typing import List, Dict, Tuple
from openai import OpenAI

from src.config import Config
from src.search import SemanticSearcher

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGChatEngine:
    """
    RAG Chat Engine combining retrieval and generation.
    
    The RAG pipeline:
    1. User query → Embedding
    2. kNN search → Retrieve relevant documents
    3. Format documents as context
    4. Generate answer with LLM using context
    """
    
    def __init__(self, openai_api_key: str = Config.OPENAI_API_KEY):
        """
        Initialize RAG chat engine.
        
        Args:
            openai_api_key (str): OpenAI API key
        """
        self.openai_client = OpenAI(api_key=openai_api_key)
        self.searcher = SemanticSearcher(openai_api_key=openai_api_key)
        self.chat_model = Config.OPENAI_CHAT_MODEL
        
        # Store conversation history for multi-turn conversations
        self.conversation_history: List[Dict] = []
    
    def retrieve_context(
        self,
        query: str,
        k: int = Config.TOP_K,
        similarity_threshold: float = Config.SIMILARITY_THRESHOLD,
    ) -> Tuple[str, List[Dict]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query (str): User query
            k (int): Number of documents to retrieve
            similarity_threshold (float): Minimum similarity score
            
        Returns:
            Tuple[str, List[Dict]]: Formatted context and raw results
        """
        # Perform semantic search
        results, _ = self.searcher.search(query, k=k)
        
        # Filter by similarity threshold
        results = self.searcher.filter_by_similarity(results, similarity_threshold)
        
        # Format results as context for LLM
        context = self.searcher.format_context(results)
        
        logger.info(f"Retrieved {len(results)} documents for context")
        return context, results
    
    def generate_response(
        self,
        query: str,
        context: str,
        conversation_history: bool = True,
    ) -> str:
        """
        Generate response using GPT with retrieved context.
        
        The prompt structure:
        1. System prompt: Define RAG assistant behavior
        2. Retrieved context: Supporting documents
        3. User query: The question
        4. Conversation history: For multi-turn dialogue
        
        Args:
            query (str): Original user query
            context (str): Retrieved document context
            conversation_history (bool): Include previous messages
            
        Returns:
            str: Generated response from LLM
        """
        try:
            # System prompt for RAG assistant
            system_prompt = """You are a helpful AI assistant grounded in provided documents.
            
Instructions:
1. Answer questions ONLY based on the provided documents
2. If the answer is not in the documents, clearly state: "I don't have information about this in the provided documents"
3. Always cite which document your answer comes from
4. Be concise and accurate
5. Structure answers clearly with bullet points when appropriate"""
            
            # Build messages for API call
            messages = [
                {"role": "system", "content": system_prompt}
            ]
            
            # Add conversation history if enabled
            if conversation_history and self.conversation_history:
                messages.extend(self.conversation_history[-4:])  # Last 2 exchanges (4 messages)
            
            # Add context and current query
            messages.append({
                "role": "user",
                "content": f"Context documents:\n\n{context}\n\nQuestion: {query}"
            })
            
            # Call GPT
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=0.7,  # Balanced between creativity and consistency
                max_tokens=1000,
                top_p=0.95,
            )
            
            assistant_message = response.choices[0].message.content
            
            # Update conversation history
            self.conversation_history.append({"role": "user", "content": query})
            self.conversation_history.append({"role": "assistant", "content": assistant_message})
            
            return assistant_message
            
        except Exception as e:
            logger.error(f"Failed to generate response: {str(e)}")
            raise
    
    def chat(
        self,
        query: str,
        k: int = Config.TOP_K,
        include_sources: bool = True,
    ) -> Dict:
        """
        Full RAG chat pipeline: retrieve and generate.
        
        Args:
            query (str): User query
            k (int): Number of documents to retrieve
            include_sources (bool): Include source documents in response
            
        Returns:
            Dict: Response with answer and metadata
        """
        logger.info(f"Processing query: {query}")
        
        try:
            # Stage 1: Retrieve context
            context, source_docs = self.retrieve_context(query, k=k)
            
            # Stage 2: Generate response
            answer = self.generate_response(query, context)
            
            # Package response
            response = {
                "query": query,
                "answer": answer,
                "source_count": len(source_docs),
                "confidence": max([doc["similarity"] for doc in source_docs], default=0),
            }
            
            if include_sources:
                response["sources"] = [
                    {
                        "content": doc["content"][:200] + "...",
                        "metadata": doc["metadata"],
                        "similarity": doc["similarity"],
                    }
                    for doc in source_docs
                ]
            
            return response
            
        except Exception as e:
            logger.error(f"Chat pipeline failed: {str(e)}")
            raise
    
    def multi_turn_chat(self, query: str, k: int = Config.TOP_K) -> Dict:
        """
        Chat supporting multiple turns/exchanges.
        
        Maintains conversation history for context-aware responses.
        
        Args:
            query (str): User query
            k (int): Number of documents to retrieve
            
        Returns:
            Dict: Response with answer and metadata
        """
        return self.chat(query, k=k, include_sources=True)
    
    def reset_conversation(self) -> None:
        """Reset conversation history for a new chat session."""
        self.conversation_history = []
        logger.info("Conversation history reset")
    
    def get_conversation_history(self) -> List[Dict]:
        """Get current conversation history."""
        return self.conversation_history.copy()


class RAGResponse:
    """Helper class to format RAG responses for display."""
    
    @staticmethod
    def format_for_display(response: Dict) -> str:
        """
        Format RAG response for pretty display.
        
        Args:
            response (Dict): Response dict from RAG chat
            
        Returns:
            str: Formatted response string
        """
        output = []
        output.append(f"\n💬 Query: {response['query']}")
        output.append(f"\n📝 Answer:\n{response['answer']}")
        
        if "sources" in response and response["sources"]:
            output.append(f"\n📚 Sources ({response['source_count']}):")
            for i, source in enumerate(response["sources"], 1):
                output.append(f"\n  [{i}] {source['metadata']} (Similarity: {source['similarity']:.3f})")
                output.append(f"      {source['content']}")
        
        output.append(f"\n⭐ Confidence: {response['confidence']:.3f}")
        return "\n".join(output)


# Standalone function for interactive chat
def interactive_rag_chat():
    """
    Launch interactive RAG chat session.
    """
    try:
        print("\n" + "="*80)
        print("🤖 RAG Chatbot Powered by Elasticsearch + OpenAI")
        print("="*80)
        print("Type 'quit' to exit, 'history' to see conversation, 'reset' to start new chat\n")
        
        chat_engine = RAGChatEngine()
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == "quit":
                    print("Goodbye! 👋")
                    break
                
                if user_input.lower() == "history":
                    history = chat_engine.get_conversation_history()
                    print("\n📜 Conversation History:")
                    for msg in history:
                        role = "👤" if msg["role"] == "user" else "🤖"
                        print(f"{role} {msg['role'].upper()}: {msg['content'][:100]}...")
                    continue
                
                if user_input.lower() == "reset":
                    chat_engine.reset_conversation()
                    print("✓ Conversation reset")
                    continue
                
                # Process query through RAG pipeline
                response = chat_engine.chat(user_input, k=5)
                print(RAGResponse.format_for_display(response))
                
            except KeyboardInterrupt:
                print("\n\nChat interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}")
                print(f"❌ Error: {str(e)}")
        
    except Exception as e:
        logger.error(f"Chat session failed: {str(e)}")
        exit(1)


if __name__ == "__main__":
    """
    Main entry point for interactive RAG chat.
    """
    interactive_rag_chat()
