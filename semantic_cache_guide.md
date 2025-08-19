# Semantic Cache Guide

This guide explains how to use and troubleshoot the semantic cache in your LLM application.

## What is Semantic Caching?

Semantic caching stores embeddings of questions and their answers in a vector database (Qdrant). When a new question is asked, the system:

1. **Embeds the new question** using OpenAI's text-embedding-3-small model
2. **Searches for similar questions** in the cache using vector similarity
3. **Returns cached answers** if the similarity score exceeds a threshold
4. **Falls back to LLM generation** if no similar questions are found

## Key Components

### 1. Similarity Threshold
- **Default**: 0.85 (lowered from 0.92 for better cache hits)
- **Range**: 0.0 to 1.0
- **Higher values**: More strict, fewer cache hits, higher quality matches
- **Lower values**: More lenient, more cache hits, potentially lower quality matches

### 2. Context Overlap
- **Default**: 0.34 (34% of document IDs must overlap)
- **Purpose**: Ensures cached answers are relevant to the current context
- **Example**: If question A retrieved docs [1,2,3] and question B retrieves docs [2,3,4], overlap is 2/3 = 0.67

## Configuration

### Environment Variables
```bash
# Cache settings
CACHE_SIM_THRESHOLD=0.85          # Similarity threshold (0.0-1.0)
CACHE_NAMESPACE=demo              # Cache namespace
QDRANT_URL=http://qdrant:6333     # Qdrant vector database URL

# Debug mode
DEBUG_CACHE=false                  # Enable debug logging
```

### Docker Compose
```yaml
environment:
  - CACHE_SIM_THRESHOLD=0.85
  - DEBUG_CACHE=false
  - CACHE_NAMESPACE=demo
  - QDRANT_URL=http://qdrant:6333
```

## Usage Examples

### 1. Basic Semantic Cache Usage
```python
import requests

# Ask a question with semantic cache enabled
response = requests.post("http://localhost:8080/ask", json={
    "question": "What is this document about?",
    "use_semantic_cache": True,
    "use_e2e_cache": False,
    "min_context_overlap": 0.34
})

print(f"Cache result: {response.json()['cache_type']}")
```

### 2. Test Semantic Similarity
```python
# Test how similar two questions are
similarity = requests.post("http://localhost:8080/test_semantic_similarity", json={
    "question1": "What is this document about?",
    "question2": "Tell me about the main topic"
})

print(f"Similarity: {similarity.json()['similarity_score']:.4f}")
```

### 3. Get Cache Statistics
```python
# Monitor cache performance
stats = requests.get("http://localhost:8080/cache_stats")
print(json.dumps(stats.json(), indent=2))
```

## Troubleshooting

### Common Issues

#### 1. No Semantic Cache Hits
**Symptoms**: All questions return `cache_type: null` or `from_cache: false`

**Solutions**:
- Lower the similarity threshold (try 0.80 or 0.75)
- Check if Qdrant is running: `docker ps | grep qdrant`
- Verify QDRANT_URL is correct
- Check backend logs: `docker logs session16_advanced_build`

#### 2. High Similarity Threshold
**Problem**: Threshold of 0.92 is too strict for most use cases

**Solution**: Lower to 0.85 or 0.80
```bash
export CACHE_SIM_THRESHOLD=0.80
docker compose up --build
```

#### 3. Context Overlap Too Strict
**Problem**: Questions with similar meaning but different document contexts don't hit cache

**Solution**: Lower the `min_context_overlap` parameter
```python
response = requests.post("http://localhost:8080/ask", json={
    "question": "Your question here",
    "use_semantic_cache": True,
    "min_context_overlap": 0.20  # Lower from 0.34
})
```

#### 4. Qdrant Connection Issues
**Symptoms**: Errors about Qdrant connection or collection not found

**Solutions**:
```bash
# Check Qdrant status
docker ps | grep qdrant

# Check Qdrant logs
docker logs qdrant

# Restart Qdrant
docker compose restart qdrant

# Verify collection exists
curl http://localhost:6333/collections
```

### Debug Mode

Enable debug logging to see what's happening:

```bash
# Set environment variable
export DEBUG_CACHE=true

# Or in docker-compose.yml
environment:
  - DEBUG_CACHE=true

# Restart the app
docker compose up --build
```

Debug output shows:
- Similarity scores
- Cache hit/miss decisions
- Qdrant operations
- Embedding generation

## Performance Optimization

### 1. Similarity Threshold Tuning
```bash
# For more cache hits (lower quality)
CACHE_SIM_THRESHOLD=0.75

# For higher quality matches (fewer hits)
CACHE_SIM_THRESHOLD=0.90

# Balanced approach
CACHE_SIM_THRESHOLD=0.85
```

### 2. Context Overlap Tuning
```python
# Strict context matching
"min_context_overlap": 0.50

# Relaxed context matching
"min_context_overlap": 0.20

# No context requirement
"min_context_overlap": 0.0
```

### 3. Batch Operations
For multiple questions, consider batching:
```python
questions = [
    "What is this document about?",
    "Tell me about the main topic",
    "Summarize the content"
]

for question in questions:
    response = requests.post("http://localhost:8080/ask", json={
        "question": question,
        "use_semantic_cache": True,
        "use_e2e_cache": False
    })
    # Process response...
```

## Monitoring and Metrics

### Cache Statistics Endpoint
```bash
curl http://localhost:8080/cache_stats
```

Returns:
```json
{
  "e2e_cache": {
    "count": 15,
    "db_path": "/app/cache/e2e_cache.sqlite"
  },
  "semantic_cache": {
    "collection_name": "llm_cache_demo",
    "vector_count": 8,
    "similarity_threshold": 0.85,
    "qdrant_url": "http://qdrant:6333"
  },
  "settings": {
    "similarity_threshold": 0.85,
    "namespace": "demo",
    "qdrant_url": "http://localhost:6333"
  }
}
```

### Key Metrics to Monitor
- **Vector count**: Number of cached questions
- **Cache hit rate**: Percentage of questions served from cache
- **Average similarity score**: How close questions are to cache entries
- **Response time**: Cache hits should be much faster

## Best Practices

### 1. Question Formulation
- Use consistent phrasing for similar concepts
- Avoid overly specific or overly vague questions
- Consider synonyms and alternative phrasings

### 2. Threshold Selection
- Start with 0.85 for most applications
- Lower to 0.80 if you need more cache hits
- Raise to 0.90 if quality is critical

### 3. Context Management
- Use appropriate `min_context_overlap` values
- Consider document structure when setting overlap requirements
- Monitor context overlap effectiveness

### 4. Cache Maintenance
- Regularly clear old cache entries
- Monitor cache size and performance
- Adjust thresholds based on usage patterns

## Example Workflow

### 1. Initial Setup
```bash
# Start services
docker compose up --build

# Check health
curl http://localhost:8080/healthz
```

### 2. First Question
```bash
curl -X POST http://localhost:8080/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "What is this document about?",
    "use_semantic_cache": true,
    "use_e2e_cache": false
  }'
```

### 3. Similar Question (Should Hit Cache)
```bash
curl -X POST http://localhost:8080/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "Tell me about the main topic",
    "use_semantic_cache": true,
    "use_e2e_cache": false
  }'
```

### 4. Monitor Performance
```bash
# Get cache stats
curl http://localhost:8080/cache_stats

# Test similarity
curl -X POST http://localhost:8080/test_semantic_similarity \
  -H 'Content-Type: application/json' \
  -d '{
    "question1": "What is this document about?",
    "question2": "Tell me about the main topic"
  }'
```

## Troubleshooting Checklist

- [ ] Qdrant container is running
- [ ] QDRANT_URL is correct
- [ ] Similarity threshold is appropriate (try 0.85)
- [ ] Context overlap is not too strict
- [ ] Debug mode is enabled if needed
- [ ] Backend logs show no errors
- [ ] Cache statistics endpoint works
- [ ] Similarity test endpoint works

## Getting Help

If you're still having issues:

1. **Check logs**: `docker logs session16_advanced_build`
2. **Verify Qdrant**: `docker logs qdrant`
3. **Test endpoints**: Use the health and stats endpoints
4. **Enable debug**: Set `DEBUG_CACHE=true`
5. **Check environment**: Verify all environment variables

The semantic cache should significantly improve response times for similar questions while maintaining answer quality through the similarity threshold and context overlap requirements.
