# Elasticsearch RAG Chatbot

A production-ready Retrieval-Augmented Generation (RAG) chatbot combining Elasticsearch vector search with OpenAI's language models. Features hybrid search merging semantic and keyword retrieval for superior accuracy.

---

## 📋 Overview

This project implements a sophisticated RAG system that retrieves relevant documents before generating responses, significantly reducing hallucinations. By augmenting prompts with verified context, the chatbot delivers accurate, grounded answers with source attribution.

**Core Capabilities:**
- ✅ Semantic search using 1536-dimensional embeddings (OpenAI)
- ✅ **Hybrid search combining BM25 keyword + vector similarity**
- ✅ Interactive CLI with multiple search modes
- ✅ Multi-turn conversations with context awareness
- ✅ Production-grade error handling and logging
- ✅ Source attribution for all responses

### Architecture Overview

```
┌──────────────────────────────────────────────┐
│ User Query (CLI / Interactive Mode)          │
└─────────────────┬──────────────────────────┘
                  │
         ┌────────▼────────┐
         │ Generate Query  │ OpenAI Embeddings
         │   Vector        │ (1536 dimensions)
         └────────┬────────┘
                  │
    ┌─────────────┴──────────────┐
    │                            │
┌───▼──────┐            ┌────────▼────────┐
│ kNN      │            │ BM25            │
│ Search   │            │ Keyword Search  │
│ Vector   │            │ Full-text       │
│ Similar  │            │ Matching        │
└───┬──────┘            └────────┬────────┘
    │                            │
    └────────────┬───────────────┘
                 │
        ┌────────▼──────────┐
        │ Score Combination │ 70% + 30%
        │ & Merging         │ (Configurable)
        └────────┬──────────┘
                 │
        ┌────────▼──────────────────┐
        │ Context Formatting        │
        │ (Top-K Documents)         │
        └────────┬──────────────────┘
                 │
        ┌────────▼──────────────────┐
        │ Prompt Augmentation       │
        │ Query + Retrieved Context │
        └────────┬──────────────────┘
                 │
        ┌────────▼──────────────────┐
        │ LLM Generation            │
        │ (OpenAI gpt-4o-mini)      │
        └────────┬──────────────────┘
                 │
        ┌────────▼──────────────────┐
        │ Response with Citations   │
        └───────────────────────────┘
```

---

## 🎯 Features

### Search Capabilities

| Feature | Pure kNN | BM25 | **Hybrid** |
|---------|----------|------|-----------|
| Semantic Understanding | ✅ | ❌ | ✅ |
| Exact Term Matching | ❌ | ✅ | ✅ |
| Synonym Handling | ✅ | ❌ | ✅ |
| Technical Terms | ❌ | ✅ | ✅ |
| **Recommended For** | Conceptual | Precise | **Most Queries** |

### User Interface

- **Interactive Mode**: Real-time search with mode switching (`mode` command toggles Hybrid ↔ Pure kNN)
- **CLI Mode**: Direct query execution with optional flags (`--hybrid`, `--pure-knn`)
- **Help System**: Comprehensive guidance on search approaches
- **Source Attribution**: Shows which documents informed each response

### Production Ready

- ✅ Comprehensive error handling and validation
- ✅ Structured logging throughout
- ✅ Environment-based configuration
- ✅ Modular architecture for testing
- ✅ Type hints for IDE support
- ✅ Batch processing optimization

---

## 🚀 Quick Setup

### Prerequisites
- Python 3.8+
- Elasticsearch 8.0+ (vector search support)
- OpenAI API key
- pip package manager

### Installation

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env: add OPENAI_API_KEY and Elasticsearch credentials
```

### Initialize

```bash
# Step 1: Create Elasticsearch index
python create_index.py

# Step 2: Ingest and embed documents
python ingest.py

# Verify ingestion completed successfully
```

---

## 💬 Usage

### Interactive Mode (Recommended)

```bash
python search.py
# or
python app.py
```

**Example Session:**
```
Search query (Hybrid): What is machine learning?
[Shows top 5 results with vector + keyword scores]

Search query (Hybrid): mode
[Switched to Pure kNN]

Search query (Pure kNN): What are transformers?
[Shows purely semantic results]

help
[Detailed explanation of search modes]
```

### Command Line Mode

```bash
# Hybrid search (default)
python search.py "What are neural networks?"

# Explicit hybrid mode
python search.py --hybrid "embeddings explained"

# Pure semantic search
python search.py --pure-knn "vector database advantages"

# RAG chat (multi-turn)
python app.py
```

### Programmatic Usage

```python
from src.search import ElasticsearchSearcher, EmbeddingClient
from src.rag_chat import RAGChatEngine

# Initialize
embedding_client = EmbeddingClient()
searcher = ElasticsearchSearcher(embedding_client)
rag_engine = RAGChatEngine(searcher)

# Hybrid search
results = searcher.search(
    query="machine learning basics",
    use_hybrid=True,
    k=5
)

# RAG chat
response = rag_engine.generate("Explain deep learning")
print(response)
```

---

## 📚 Example Queries

### Semantic Search Excels At
```
"What is artificial intelligence?"           → Conceptual understanding
"Tell me about self-driving cars"            → Synonym matching ("autonomous vehicles")
"Explain deep learning"                      → Related neural network concepts
```

### Keyword Search Excels At
```
"What is Python?"                            → Exact terminology matching
"Find documents about BERT transformer"      → Acronyms and specific models
"Which papers mention 'attention mechanism'?"  → Phrase matching
```

### Hybrid Search Excels At (Recommended)
```
"How can transformers be used in NLP?"       → Both semantic AND terminology precision
"What embeddings models exist?"              → Recalls specific models + semantic concepts
"Explain the difference between RNN and CNN" → Exact terms + semantic understanding
```

---

## 🔍 Why Elasticsearch for Vector Search

### Native Dense Vector Support

Elasticsearch's `dense_vector` field type natively indexes vectors using HNSW (Hierarchical Navigable Small World), enabling fast approximate nearest-neighbor search without external specialized systems.

### Unified Hybrid Search

Combine kNN and BM25 in single database—no need for separate vector and keyword systems:

```json
{
  "bool": {
    "must": [
      {"knn": {"content_vector": {"query_vector": [...], "k": 10}}},
      {"match": {"content": "machine learning"}}
    ]
  }
}
```

### Multi-Signal Retrieval

- **kNN (Vector Similarity)**: 70% weight, captures semantic meaning
- **BM25 (Keywords)**: 30% weight, ensures terminology precision
- **Combined Score**: Neither signal dominates; weaknesses of one offset by strengths of the other

### Flexible Similarity Metrics

- **Cosine similarity** (recommended): 0-1 range, normalized vectors
- **Dot product**: Raw similarity for non-normalized embeddings
- **L2 distance**: Euclidean distance-based matching

### Metadata Integration

Filter by document properties while searching:
```python
# Find recent Python documentation matching semantic query
results = es.search(
    index="docs",
    body={
        "query": {
            "bool": {
                "must": [
                    {"knn": {"vector_field": {...}}},
                    {"term": {"category": "Python"}},
                    {"range": {"date": {"gte": "2024-01-01"}}}
                ]
            }
        }
    }
)
```

### Operational Advantages

- **No vendor lock-in**: Open source, self-hosted option
- **Scalability**: Millions of vectors with replication
- **Maturity**: Production-proven in thousands of deployments
- **Rich tooling**: Kibana visualizations, monitoring, alerting
- **Single system**: Unified data platform vs. multiple specialized tools

---

## 📁 Project Structure

```
ElasticSearch chatbot/
├── README.md                    # Documentation
├── requirements.txt             # Dependencies
├── .env.example                 # Configuration template
│
├── search.py                    # ⭐ Standalone: Hybrid/semantic search
├── create_index.py              # Standalone: Index creation
├── ingest.py                    # Standalone: Document ingestion
├── rag_chat.py                  # Standalone: RAG chat engine
├── app.py                       # Standalone: CLI chatbot
│
├── src/                         # Modular components
│   ├── __init__.py
│   ├── config.py               # Configuration loading
│   ├── create_index.py         # Index management
│   ├── ingest.py               # Ingestion pipeline
│   ├── search.py               # Hybrid/semantic search
│   └── rag_chat.py             # RAG orchestration
│
└── data/
    └── docs.txt                # 40 educational paragraphs on RAG, embeddings, vectors
```

---

## 🔧 Configuration

### Environment Variables (.env)

```bash
# Required
OPENAI_API_KEY=sk-...

# Elasticsearch (defaults to localhost)
ELASTICSEARCH_HOST=localhost
ELASTICSEARCH_PORT=9200
ELASTICSEARCH_USER=elastic
ELASTICSEARCH_PASSWORD=changeme
ELASTICSEARCH_INDEX=rag_chatbot_demo

# Models
EMBEDDING_MODEL=text-embedding-3-small      # (1536 dimensions)
CHAT_MODEL=gpt-4o-mini

# Search parameters
TOP_K=5                                      # Results to retrieve
CHUNK_SIZE=256                               # Tokens per chunk
CHUNK_OVERLAP=50                             # Overlap tokens

# Hybrid search weights
VECTOR_WEIGHT=0.7                            # 70% semantic
KEYWORD_WEIGHT=0.3                           # 30% keyword

DEBUG=False
```

---

## 📊 Performance

| Operation | Latency | Notes |
|-----------|---------|-------|
| Query embedding | 100-500ms | OpenAI API call |
| kNN search | 10-50ms | Per 1M documents |
| BM25 search | 5-20ms | Per 1M documents |
| Score combination | <1ms | In-memory |
| LLM generation | 1-3s | Depends on context |
| **Total RAG latency** | **1.2-3.5s** | End-to-end per query |

---

## 🧪 Testing & Troubleshooting

### Verify Setup

```bash
# Test Elasticsearch connection
python -c "from src.create_index import get_elasticsearch_client; es = get_elasticsearch_client(); print('Connected!')"

# Check configuration
python -c "from src.config import Config; print(f'Models: {Config.EMBEDDING_MODEL}, {Config.CHAT_MODEL}')"

# Test search
python search.py "What is machine learning?"

# Test RAG chat
python app.py
```

### Common Issues

**Elasticsearch connection refused**
```bash
# Ensure Elasticsearch is running
docker run -d -p 9200:9200 -e discovery.type=single-node \
  docker.elastic.co/elasticsearch/elasticsearch:8.0.0
```

**OpenAI API errors**
- Verify `OPENAI_API_KEY` is correct in `.env`
- Check API usage at https://platform.openai.com/account/usage
- Ensure API key has embeddings and chat permissions

**No search results**
- Run `python create_index.py` then `python ingest.py`
- Verify documents ingested: `python app.py` and type `stats`

**Poor retrieval quality**
- Try switching search modes: `mode` command in interactive mode
- Adjust hybrid weights in `.env` (default 70/30)
- Check document relevance to your queries

---

## 📚 Documentation

- **[data/docs.txt](data/docs.txt)** - 40 educational paragraphs on RAG, embeddings, vectors, chunking, prompt engineering, Elasticsearch
- **[.env.example](.env.example)** - Configuration template with all available options
- **[search.py](search.py)** - 817 lines with comprehensive module docstring explaining hybrid search

---

## 🤝 Future Enhancements

- [ ] Web API (FastAPI/Flask)
- [ ] UI (Streamlit/React)
- [ ] Query caching for performance
- [ ] Alternative embedding models (local, open-source)
- [ ] A/B testing framework for prompt variations
- [ ] Re-ranking with cross-encoders
- [ ] Document metadata filtering UI
- [ ] Citation with page numbers
- [ ] Token counting and cost optimization
- [ ] Batch query processing

---

## 📄 License

Open source project released under MIT License.

---

## 💡 Key Concepts

**Embeddings**: Numerical vectors representing text meaning (1536 dimensions for text-embedding-3-small)

**kNN Search**: Finding K nearest neighbors in vector space—fast semantic matching

**BM25**: Probabilistic relevance framework for full-text keyword search

**Hybrid Search**: Combining kNN² + BM25 scores for balanced retrieval

**RAG**: Retrieval-Augmented Generation—grounding LLM responses in retrieved documents

**HNSW**: Hierarchical Navigable Small World—fast approximate nearest-neighbor indexing

**Cosine Similarity**: Measuring angle between vectors (0-1 after normalization)

**Hallucinations**: LLMs generating plausible but false information—mitigated by RAG

---

## ❓ FAQ

**Q: Can I use a different embedding model?**  
A: Yes, any model producing 384-3072 dimensional vectors. Update `EMBEDDING_MODEL` and regenerate embeddings.

**Q: How many documents can this handle?**  
A: Easily 100K-10M with single or distributed Elasticsearch. Scales horizontally with clusters.

**Q: What's the monthly cost?**  
A: Primarily OpenAI API: ~$2-5/month for typical usage (embeddings ~$0.02/1M tokens, chat ~$0.15/1M tokens).

**Q: Can I replace OpenAI with open-source models?**  
A: Yes, use HuggingFace embeddings and local LLMs (Llama, Mistral). Modify `src/search.py` and `src/rag_chat.py`.

**Q: How to prevent hallucinations?**  
A: RAG bounds responses to retrieved documents. Use system prompts: "Use only provided documents." Verify retrieval quality.

**Q: What's the difference between hybrid and pure search?**  
A: Hybrid combines semantic (70%) + keyword (30%) for balanced results. Pure kNN is better for conceptual queries, pure BM25 for exact terminology.

---

**Built for production RAG systems** 🚀
