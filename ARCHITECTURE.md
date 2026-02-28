# 📐 Technical Architecture Guide

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          User Interface                              │
│                      (CLI Interactive Chat)                          │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Application Layer (app.py)                        │
│  - Route commands (setup, chat, demo)                               │
│  - Initialize components                                             │
│  - Display formatted responses                                       │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
    ┌────────────┐   ┌───────────┐   ┌──────────────┐
    │  Config    │   │ RAG Chat  │   │ Data Load    │
    │  (config)  │   │  (rag_chat)  │   │  (ingest)    │
    └────────────┘   └───────────┘   └──────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
   ┌────────────┐  ┌──────────────┐  ┌─────────────┐
   │  Search    │  │ Embedding    │  │   Index     │
   │  (search)  │  │ Generation   │  │   Manager   │
   │            │  │ (ingest,     │  │(create_index)
   │ kNN Query  │  │  rag_chat)   │  │             │
   └─────┬──────┘  └──────┬───────┘  └──────┬──────┘
         │                │                 │
         └────────────────┼─────────────────┘
                          │
        ┌─────────────────┴─────────────────┐
        │                                   │
        ▼                                   ▼
  ┌──────────────────┐          ┌──────────────────┐
  │ Elasticsearch    │          │  OpenAI API      │
  │ (Vector DB)      │          │  (Embed + Chat)  │
  │                  │          │                  │
  │ - Dense Vectors  │          │ Text→Embedding   │
  │ - kNN Search     │          │ Context→Answer   │
  │ - Cosine Sim     │          │                  │
  └──────────────────┘          └──────────────────┘
```

---

## Data Flow: Complete RAG Pipeline

### 1️⃣ Initialization Phase (One-Time Setup)

```
Setup Command
    ↓
Config Validation (OPENAI_API_KEY check)
    ↓
Elasticsearch Connection
    ↓
Index Creation (dense_vector mapping)
    ├─ Vector field: 1536 dimensions
    ├─ Similarity: cosine
    └─ kNN enabled
    ↓
Load Documents (data/docs.txt)
    ↓
Chunking (DocumentChunker)
    ├─ Split at sentence boundaries
    └─ Add overlap for context
    ↓
Embedding Generation (OpenAI embedding API)
    ├─ Batch process chunks
    └─ Get 1536-dim vectors
    ↓
Elasticsearch Ingestion
    ├─ Index documents with vectors
    ├─ Store metadata
    └─ Enable kNN search
    ↓
System Ready ✓
```

### 2️⃣ Chat Query Phase (Per User Interaction)

```
User Query
    ↓
SemanticSearcher.search()
    ├─ Step 1: Embed query
    │   ├─ OpenAI API call
    │   └─ Get 1536-dim vector
    │
    ├─ Step 2: kNN search
    │   ├─ Query: "knn" on content_vector
    │   ├─ k=5 (top 5 docs)
    │   ├─ num_candidates=50 (for refinement)
    │   └─ Return results with scores
    │
    └─ Step 3: Filter results
        ├─ Remove low similarity (< 0.5)
        └─ Sort by relevance
    ↓
Retrieved Documents (with cosine similarity scores)
    ↓
RAGChatEngine.generate_response()
    ├─ Format context from documents
    ├─ Build messages:
    │   ├─ System prompt (RAG instructions)
    │   ├─ Context (retrieved docs)
    │   └─ User query
    │
    ├─ GPT-4o-mini API call
    └─ Get response
    ↓
Format Response
    ├─ Answer text
    ├─ Source documents
    └─ Confidence score
    ↓
Display to User
```

---

## Key Components Deep Dive

### Config Module (`src/config.py`)

**Purpose:** Centralized configuration management  
**Features:**
- Environment variable loading (.env support)
- Sensible defaults
- Validation
- URL builders

```python
Config.OPENAI_API_KEY          # OpenAI authentication
Config.ELASTICSEARCH_HOST       # ES server address
Config.VECTOR_DIMENSION         # 1536 for embedding-3-small
Config.SIMILARITY_METRIC        # "cosine"
Config.TOP_K                    # Documents to retrieve
```

---

### Index Manager (`src/create_index.py`)

**Purpose:** Elasticsearch index lifecycle management  
**Workflow:**
1. Connect to Elasticsearch
2. Delete old index (fresh start)
3. Create new index with mappings
4. Verify structure
5. Report statistics

**Index Design:**
```json
Index: "rag-documents"
  ├─ content_vector (dense_vector, 1536 dims, cosine)
  ├─ content (text field)
  ├─ metadata (keyword field)
  ├─ doc_id (keyword field)
  ├─ chunk_index (integer)
  └─ created_at (date)
```

**Why This Design:**
- `dense_vector`: Core for semantic search
- `cosine`: Best for text embeddings
- `content`: Full text storage for context
- `metadata`: Filtering and citations
- `chunk_index`: Ordering reconstructed documents

---

### Ingestion Pipeline (`src/ingest.py`)

**Three Key Classes:**

**DocumentChunker**
```
Large Document
    ↓ (split at sentence boundaries)
Chunk 1 + Overlap ─┐
                  ├─ Chunk 2 + Overlap
                  └─ Chunk 3 + ...
```

- Preserves semantics
- Maintains context with overlap
- Handles orphaned text gracefully

**EmbeddingGenerator**
```
Text → OpenAI API → [1536 floats] → Vector
```

- Batch processing support
- Error handling
- Token counting aware

**DocumentIngester**
```
Document → Chunk → Embed → Index
```

- Orchestrates full pipeline
- Tracks progress
- Handles failures gracefully

---

### Search Engine (`src/search.py`)

**SemanticSearcher Class**

**1. Query Embedding:**
```python
query_vector = embed("What is semantic search?")
# Result: [0.0231, -0.1523, ..., 0.0128]  # 1536 floats
```

**2. kNN Search:**
```
Query Vector
    ↓
Elasticsearch kNN Query
    ├─ field: content_vector
    ├─ query_vector: [...]
    ├─ k: 5
    └─ num_candidates: 50
    ↓
Find 5 closest vectors using cosine distance
    ↓
Return with similarity scores
```

**3. Result Ranking:**
```
Document 1: Similarity 0.892 ✓
Document 2: Similarity 0.856 ✓
Document 3: Similarity 0.821 ✓
Document 4: Similarity 0.403 ✗ (below threshold)
Document 5: Similarity 0.321 ✗
```

---

### RAG Engine (`src/rag_chat.py`)

**RAG Pipeline Stages:**

**Stage 1: Retrieval**
```python
context, sources = retrieve_context(query)
# Returns top-K documents with metadata
```

**Stage 2: Prompt Construction**
```
System Prompt:
"You are a RAG assistant. Answer ONLY from provided documents."

Context:
"[Document 1] ...\n[Document 2] ...\n..."

User Query:
"What is semantic search?"
```

**Stage 3: Generation**
```python
response = openai.ChatCompletion.create(
    model="gpt-4o-mini",
    messages=[system, context, query],
    temperature=0.7  # Balanced output
)
```

**Stage 4: Response Formatting**
```python
{
    "query": "What is semantic search?",
    "answer": "Semantic search ...",
    "source_count": 3,
    "confidence": 0.892,
    "sources": [
        {"content": "...", "similarity": 0.892},
        ...
    ]
}
```

---

## Technology Choices & Why

### Elasticsearch for Vector Database

| Aspect | Why Elasticsearch |
|--------|-------------------|
| **kNN Search** | Native dense_vector support with fast indexing |
| **Scalability** | Cluster support for billions of vectors |
| **Cosine Similarity** | Standard similarity metric for text embeddings |
| **Full-Text Search** | Can combine semantic + keyword search |
| **Production Ready** | Battle-tested, widely used |
| **Cost** | Self-hosted or cloud-managed options |

### OpenAI Models

| Model | Choice | Rationale |
|-------|--------|-----------|
| **text-embedding-3-small** | Embedding | 1536 dims, fast, accurate, cost-effective |
| **gpt-4o-mini** | Chat | Intelligent output, fast responses, good cost-benefit |

### Python Architecture

**Modular Design:**
```
app.py (CLI router)
    ├─ config (Configuration)
    ├─ create_index (ES management)
    ├─ ingest (Data pipeline)
    ├─ search (Semantic search)
    └─ rag_chat (RAG orchestration)
```

**Benefits:**
- ✅ Each module independently testable
- ✅ Easy to extend or replace components
- ✅ Clear separation of concerns
- ✅ Reusable in API servers, notebooks, etc.

---

## Performance Characteristics

### Latency Profile

```
User Query
    ↓ 100ms (OpenAI embedding API)
Query Vector
    ↓ 10-50ms (Elasticsearch kNN search)
Retrieved Documents
    ↓ 200-500ms (GPT-4o-mini response generation)
Final Answer
    ↓ Total: 310-650ms
```

### Memory Usage

```
Configuration:        < 1 MB
Loaded Models:        0 MB (API-based)
In-Memory Cache:      < 10 MB (conversation history)
Index Data:           ≈ 0.5 MB per 1000 chunks
```

### Scalability

```
Single Elasticsearch Node:
  └─ < 10M vectors (50 GB storage)

Elasticsearch Cluster:
  └─ Unlimited vectors (distributed)

API Rate Limits:
  ├─ OpenAI: 3500 RPM (embedding)
  ├─ OpenAI: 90k TPM (chat)
  └─ Custom: Depends on quota
```

---

## Error Handling Strategy

```
User Input
    ├─ Config Validation ─┐
    │   └─ If invalid ────┼─→ Log & Exit
    │
    ├─ Elasticsearch Connection ─┐
    │   └─ If failed ─────────────┼─→ Retry & Fallback
    │
    ├─ Query Embedding ─┐
    │   └─ If fails ──┼─→ Log error & inform user
    │
    ├─ kNN Search ─┐
    │   └─ If fails ─┼─→ Try hybrid search
    │
    └─ LLM Generation ─┐
        └─ If fails ──┼─→ Return raw context
```

---

## Security Considerations

1. **API Keys**: Stored in `.env`, never in code
2. **Elasticsearch Auth**: Basic auth with credentials
3. **Data Privacy**: Never log API responses
4. **Input Validation**: Sanitize user inputs
5. **Rate Limiting**: Use OpenAI quotas

---

## Deployment Patterns

### Local Development
```
python app.py setup
python app.py chat
```

### Docker Container
```
docker build -t rag-chatbot .
docker run -e OPENAI_API_KEY=... rag-chatbot
```

### Kubernetes
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-chatbot
spec:
  containers:
    - name: rag-chatbot
      image: rag-chatbot:latest
      env:
        - name: OPENAI_API_KEY
          valueFrom: secretKeyRef
```

### Cloud Services
- **Elasticsearch**: Elastic Cloud / AWS OpenSearch
- **Chat Interface**: FastAPI + Cloud Run / Lambda
- **Storage**: Object storage for documents

---

## Monitoring & Observability

```python
# Track metrics
metrics = {
    "queries_per_hour": count,
    "avg_latency_ms": timing,
    "index_size_bytes": size,
    "api_costs": charges,
    "cache_hit_rate": ratio,
}

# Log structured events
logger.info({
    "event": "chat_query",
    "query": user_query,
    "latency_ms": duration,
    "result_count": len(results),
})
```

---

## Testing Strategy

**Unit Tests:**
```python
# Test each module independently
test_config.py
test_search.py
test_ingest.py
test_rag_chat.py
```

**Integration Tests:**
```python
# Test modules working together
test_e2e_rag_pipeline.py
test_elasticsearch_integration.py
```

**Performance Tests:**
```python
# Benchmark critical paths
benchmark_embedding_latency.py
benchmark_knn_search_latency.py
```

---

## Future Architecture Enhancements

### Short-term
- FastAPI REST server
- Web UI (React/Streamlit)
- Query caching layer
- Metrics collection

### Medium-term
- Multi-index sharding
- Cross-modal search (text + images)
- Re-ranking with cross-encoders
- Query expansion / decomposition

### Long-term
- Distributed embedding generation
- Feedback loop for model refinement
- Multi-tenant support
- GraphQL API

---

## Conclusion

This architecture demonstrates:
- ✅ **Scalability**: Handles large document collections
- ✅ **Efficiency**: Fast semantic search with kNN
- ✅ **Accuracy**: LLM generation with grounding
- ✅ **Maintainability**: Clean modular code
- ✅ **Production-Ready**: Error handling, logging, validation

Perfect starting point for enterprise RAG applications!
