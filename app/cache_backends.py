from __future__ import annotations
import os
import sqlite3
import time
from typing import Optional, Tuple, List, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_openai.embeddings import OpenAIEmbeddings

# --- E2E Cache (SQLite) -------------------------------------------------------

class E2ECache:
    def __init__(self, db_path: str = './cache/e2e_cache.sqlite', default_ttl_seconds: int = 7 * 24 * 3600):
        self.db_path = db_path
        self.default_ttl = default_ttl_seconds
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as con:
            cur = con.cursor()
            cur.execute(
                'CREATE TABLE IF NOT EXISTS responses ('
                '   cache_key TEXT PRIMARY KEY,'
                '   answer TEXT NOT NULL,'
                '   created_at INTEGER NOT NULL,'
                '   ttl_seconds INTEGER NOT NULL,'
                '   meta_json TEXT'
                ')'
            )
            con.commit()

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as con:
            cur = con.cursor()
            cur.execute('SELECT answer, created_at, ttl_seconds, meta_json FROM responses WHERE cache_key=?', (cache_key,))
            row = cur.fetchone()
            if not row:
                return None
            answer, created_at, ttl_seconds, meta_json = row
            if int(time.time()) > created_at + ttl_seconds:
                # expired: drop entry
                cur.execute('DELETE FROM responses WHERE cache_key=?', (cache_key,))
                con.commit()
                return None
            return {'answer': answer, 'created_at': created_at, 'ttl_seconds': ttl_seconds, 'meta': meta_json}

    def set(self, cache_key: str, answer: str, ttl_seconds: Optional[int] = None, meta: Optional[dict] = None):
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        with sqlite3.connect(self.db_path) as con:
            cur = con.cursor()
            cur.execute(
                'REPLACE INTO responses(cache_key, answer, created_at, ttl_seconds, meta_json) VALUES(?,?,?,?,?)',
                (cache_key, answer, int(time.time()), ttl, (meta and __import__('json').dumps(meta)) or None)
            )
            con.commit()


# --- Semantic Cache (Qdrant) --------------------------------------------------

class SemanticCache:
    """A prompt-level semantic cache backed by Qdrant.
    
    Each cache entry stores:
      - prompt embedding vector
      - payload: {'question': str, 'answer': str, 'doc_ids': list[str], 'model': str, 'created_at': int}
    """
    def __init__(
        self,
        collection: str = 'llm_cache',
        qdrant_url: str = 'http://qdrant:6333',
        vector_size: int = 1536,
        distance = Distance.COSINE,
        similarity_threshold: float = 0.85,  # Lowered from 0.92 for better cache hits
        namespace: str = 'default',
        embedding_model: str = 'text-embedding-3-small',
        debug: bool = False,
    ):
        self.collection = f'{collection}_{namespace}'
        self.similarity_threshold = similarity_threshold
        self.debug = debug
        self.client = QdrantClient(url=qdrant_url)
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self._ensure_collection(vector_size, distance)
        self.qdrant_url = qdrant_url # Store the URL for get_stats

    def _ensure_collection(self, vector_size: int, distance):
        try:
            has = self.client.get_collection(self.collection)
        except Exception as e:
            if self.debug:
                print(f"Collection check failed: {e}")
            has = None
        if not has:
            try:
                self.client.recreate_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=vector_size, distance=distance),
                )
                if self.debug:
                    print(f"Created collection: {self.collection}")
            except Exception as e:
                if self.debug:
                    print(f"Failed to create collection: {e}")
                raise

    def _embed(self, text: str) -> list[float]:
        try:
            vec = self.embeddings.embed_query(text)
            return vec
        except Exception as e:
            if self.debug:
                print(f"Embedding failed: {e}")
            raise

    def lookup(self, question: str, top_k: int = 3) -> Optional[Dict[str, Any]]:
        try:
            vec = self._embed(question)
            res = self.client.search(
                collection_name=self.collection,
                query_vector=vec,
                limit=top_k,
                with_payload=True,
            )
            if not res:
                if self.debug:
                    print(f"No search results for: {question[:50]}...")
                return None
            
            top = res[0]
            score = top.score
            if score is None:
                if self.debug:
                    print(f"No score for top result")
                return None
            
            if self.debug:
                print(f"Top similarity score: {score:.4f} (threshold: {self.similarity_threshold})")
                print(f"Top result question: {top.payload.get('question', 'N/A')[:50]}...")
            
            # Qdrant returns higher is better for cosine similarity (1.0 = exact). Use threshold.
            if score >= self.similarity_threshold:
                if self.debug:
                    print(f"Cache HIT! Score: {score:.4f}")
                return top.payload
            else:
                if self.debug:
                    print(f"Cache MISS! Score {score:.4f} < threshold {self.similarity_threshold}")
                return None
                
        except Exception as e:
            if self.debug:
                print(f"Semantic cache lookup failed: {e}")
            return None

    def upsert(self, question: str, answer: str, doc_ids: list[str], model: str):
        try:
            vec = self._embed(question)
            payload = {
                'question': question,
                'answer': answer,
                'doc_ids': doc_ids,
                'model': model,
                'created_at': int(__import__('time').time()),
            }
            self.client.upsert(
                collection_name=self.collection,
                points=[
                    {
                        'id': __import__('uuid').uuid4().hex,
                        'vector': vec,
                        'payload': payload,
                    }
                ]
            )
            if self.debug:
                print(f"Added to semantic cache: {question[:50]}...")
        except Exception as e:
            if self.debug:
                print(f"Failed to upsert to semantic cache: {e}")
            raise

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics for monitoring"""
        try:
            info = self.client.get_collection(self.collection)
            return {
                'collection_name': self.collection,
                'vector_count': info.vectors_count,
                'similarity_threshold': self.similarity_threshold,
                'qdrant_url': str(self.qdrant_url),  # Use the stored URL instead
            }
        except Exception as e:
            return {'error': str(e)}

    def clear(self):
        """Clear the semantic cache collection"""
        try:
            self.client.delete_collection(self.collection)
            self._ensure_collection(1536, Distance.COSINE)
            if self.debug:
                print(f"Cleared semantic cache: {self.collection}")
        except Exception as e:
            if self.debug:
                print(f"Failed to clear semantic cache: {e}")
            raise

    def update_similarity_threshold(self, new_threshold: float):
        """Update the similarity threshold dynamically"""
        if not 0.0 <= new_threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        
        old_threshold = self.similarity_threshold
        self.similarity_threshold = new_threshold
        
        if self.debug:
            print(f"Updated similarity threshold from {old_threshold:.4f} to {new_threshold:.4f}")
        
        return old_threshold
