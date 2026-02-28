# 🚀 Quick Start Guide

Get your RAG chatbot running in 5 minutes!

## Prerequisites
- Python 3.8+
- Elasticsearch 8.0+ running
- OpenAI API key

## Step 1: Setup Environment

```bash
# Navigate to project directory
cd ElasticSearch\ chatbot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Configure

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

## Step 3: Initialize System

```bash
# Create Elasticsearch index and ingest sample documents
python app.py setup
```

## Step 4: Run Chatbot

```bash
# Start interactive chat
python app.py chat

# Or try demo with preset queries
python app.py demo
```

## Usage Commands

```bash
# Interactive chat
python app.py               # or: python app.py chat

# Quick demo
python app.py demo

# Reinitialize system
python app.py setup

# Help
python app.py help
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Connection refused | Ensure Elasticsearch is running: `docker run -d -p 9200:9200 -e xpack.security.enabled=false docker.elastic.co/elasticsearch/elasticsearch:latest` |
| No documents found | Run `python app.py setup` to ingest documents |
| OpenAI error | Verify `OPENAI_API_KEY` in `.env` is valid |
| Module not found | Ensure you're in project directory and venv is activated |

## Next Steps

- Read [README.md](README.md) for complete documentation
- Modify `data/docs.txt` with your own documents
- Customize prompts in `src/rag_chat.py`
- Check logs for debugging: Set `LOG_LEVEL=DEBUG` in `.env`

## Architecture Overview

```
User Query → Embedding → Elasticsearch kNN → Context → GPT → Answer
```

**Key Components:**
- `src/config.py`: Configuration management
- `src/create_index.py`: Index setup  
- `src/ingest.py`: Document ingestion
- `src/search.py`: Semantic search
- `src/rag_chat.py`: RAG pipeline
- `app.py`: Main entry point

**Technologies:**
- Elasticsearch: Vector database with kNN search
- OpenAI: Embeddings (text-embedding-3-small) & Chat (gpt-4o-mini)
- Dense vectors with cosine similarity

Happy chatting! 🎉
