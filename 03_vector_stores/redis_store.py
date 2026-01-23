import redis
import numpy as np
from typing import List

class RedisVectorStore:
    def __init__(self, host="localhost", port=6379):
        self.r = redis.Redis(host=host, port=port)

    def add(self, key: str, embedding: List[float], text: str, metadata: dict):
        self.r.hset(
            key,
            mapping={
                "embedding": np.array(embedding).tobytes(),
                "text": text,
                "meta": str(metadata)
            }
        )

    def search(self, query_emb: List[float], keys: List[str], k=5):
        # simplified for learning
        results = []
        q = np.array(query_emb)

        for key in keys:
            emb = np.frombuffer(self.r.hget(key, "embedding"))
            score = np.dot(q, emb)
            results.append((score, key))

        results.sort(reverse=True)
        return results[:k]
