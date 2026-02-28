"""
RAG Chatbot CLI Application

Simple command-line interface for interacting with the RAG chatbot.
Provides a user-friendly chat interface that:
- Accepts user queries
- Processes through RAG pipeline
- Displays answers with source documents
- Handles user commands and exits gracefully
"""

import sys
import logging
from typing import Optional
from rag_chat import RAGChatEngine

# Configure logging
logging.basicConfig(
    level=logging.WARNING,  # Show only warnings and errors in CLI
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


class ChatbotUI:
    """Handles CLI user interface and formatting."""
    
    @staticmethod
    def print_header():
        """Display application header."""
        print("\n" + "="*80)
        print(" " * 20 + "🤖 RAG Chatbot - Powered by Elasticsearch & OpenAI")
        print("="*80)
        print("\nWelcome to the RAG (Retrieval-Augmented Generation) Chatbot!")
        print("This chatbot retrieves relevant documents and generates grounded answers.")
        print("\nCommands:")
        print("  • Type your question to get a grounded answer")
        print("  • Type 'help' for more information")
        print("  • Type 'exit' or 'quit' to close the chatbot")
        print("\n" + "-"*80 + "\n")
    
    @staticmethod
    def print_help():
        """Display help information."""
        help_text = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                              RAG CHATBOT HELP                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

WHAT IS RAG (Retrieval-Augmented Generation)?
──────────────────────────────────────────────
RAG combines document retrieval with AI language generation to create grounded,
accurate answers that are backed by actual documents.

HOW IT WORKS:
1. Your question is converted to an embedding vector
2. Elasticsearch searches for the most relevant documents
3. Retrieved documents are formatted as context
4. GPT-4o-mini generates an answer using ONLY that context
5. The answer is displayed with source documents

KEY BENEFITS:
  ✓ Answers are grounded in actual documents
  ✓ You can see which documents support the answer
  ✓ Reduces hallucinations (false information)
  ✓ Works with up-to-date, private documents
  ✓ More accurate than using LLM alone

EXAMPLE QUERY:
  "What is semantic search?"
  
The chatbot will:
  1. Search for documents about semantic search
  2. Retrieve the top 5 most relevant documents
  3. Build context from those documents
  4. Generate answer using that context
  5. Show you which documents were used

TIPS FOR BEST RESULTS:
  • Ask specific, clear questions
  • Use domain-specific terminology if available
  • Questions about documents in the knowledge base work best

Type 'exit' or 'quit' to close the chatbot.
"""
        print(help_text)
    
    @staticmethod
    def print_separator(char: str = "─", length: int = 80):
        """Print a formatted separator line."""
        print(char * length)
    
    @staticmethod
    def format_response(response: dict) -> str:
        """
        Format RAG response for display.
        
        Args:
            response (dict): Response from RAG engine with answer and sources
            
        Returns:
            str: Formatted response string
        """
        output = []
        
        # Answer section
        output.append("\n" + "┌" + "─"*78 + "┐")
        output.append("│ " + "ANSWER".center(76) + " │")
        output.append("└" + "─"*78 + "┘\n")
        output.append(response["answer"])
        
        # Sources section
        if response["sources"]:
            output.append("\n\n" + "┌" + "─"*78 + "┐")
            output.append("│ " + f"SOURCES ({response['num_sources']} documents)".center(76) + " │")
            output.append("└" + "─"*78 + "┘\n")
            
            for idx, source in enumerate(response["sources"], 1):
                output.append(f"[Source {idx}] {source['source']}")
                output.append(f"  Relevance Score: {source['relevance']:.3f}")
                output.append(f"  Content Preview: {source['content']}\n")
        
        return "\n".join(output)
    
    @staticmethod
    def print_error(message: str):
        """Display error message in user-friendly format."""
        print(f"\n❌ Error: {message}")
        print("   Please try again or type 'exit' to quit.\n")
    
    @staticmethod
    def print_loading():
        """Display loading indicator."""
        print("\n⏳ Processing your query...")


class RAGChatbotApp:
    """
    Main chatbot application.
    
    Manages the chat loop and coordinates between user input
    and RAG pipeline.
    """
    
    def __init__(self):
        """Initialize the chatbot application."""
        try:
            self.engine = RAGChatEngine()
            self.ui = ChatbotUI()
            self.running = True
            logger.info("RAG Chatbot initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG Chatbot: {str(e)}")
            print(f"\n❌ Error initializing chatbot: {str(e)}")
            print("   Make sure:")
            print("   1. Elasticsearch is running (localhost:9200)")
            print("   2. OPENAI_API_KEY is set in .env")
            print("   3. You've run create_index.py and ingest.py")
            sys.exit(1)
    
    def process_input(self, user_input: str) -> Optional[dict]:
        """
        Process user input and handle special commands.
        
        Args:
            user_input (str): Raw user input
            
        Returns:
            dict: Response from RAG engine, or None if command handled
        """
        user_input = user_input.strip()
        
        if not user_input:
            return None
        
        # Handle exit commands
        if user_input.lower() in ["exit", "quit", "q"]:
            self.running = False
            return None
        
        # Handle help command
        if user_input.lower() == "help":
            self.ui.print_help()
            return None
        
        # Process as query through RAG pipeline
        try:
            self.ui.print_loading()
            response = self.engine.chat(user_input, k=5, verbose=False)
            return response
        except KeyboardInterrupt:
            print("\n\nOperation cancelled by user")
            self.running = False
            return None
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            self.ui.print_error(str(e))
            return None
    
    def run(self):
        """
        Run the chatbot application.
        
        Main event loop that:
        1. Displays header
        2. Prompts for user input
        3. Processes input through RAG pipeline
        4. Displays formatted response
        5. Repeats until user exits
        """
        self.ui.print_header()
        
        while self.running:
            try:
                # Prompt for user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Process input
                response = self.process_input(user_input)
                
                # Display response if we have one
                if response:
                    formatted = self.ui.format_response(response)
                    print(formatted)
                    print()
                
            except KeyboardInterrupt:
                # Handle Ctrl+C gracefully
                print("\n")
                self.running = False
            except Exception as e:
                logger.error(f"Unexpected error in chat loop: {str(e)}")
                self.ui.print_error(f"Unexpected error: {str(e)}")
        
        # Display goodbye message
        self.print_goodbye()
    
    @staticmethod
    def print_goodbye():
        """Display goodbye message."""
        print("\n" + "="*80)
        print(" " * 25 + "Thank you for using RAG Chatbot!")
        print(" " * 20 + "Goodbye! 👋 Have a great day!")
        print("="*80 + "\n")


def main():
    """
    Main entry point for the application.
    
    Initializes and runs the chatbot.
    """
    try:
        # Create and run the chatbot app
        app = RAGChatbotApp()
        app.run()
        
    except KeyboardInterrupt:
        print("\n\nApplication terminated by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        print(f"\n❌ Fatal Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
