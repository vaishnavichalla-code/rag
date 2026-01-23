from rank_bm25 import BM25Okapi
import numpy as np

class HybridSearch:
    def __init__(self, docs):
        self.docs = docs
        self.bm25 = BM25Okapi([d.split() for d in docs])

    def search(self, query, embeddings, query_emb, alpha=0.5):
        bm25_scores = self.bm25.get_scores(query.split())
        vector_scores = np.dot(embeddings, query_emb)

        final = alpha * bm25_scores + (1 - alpha) * vector_scores
        top = np.argsort(final)[-5:][::-1]
        return [self.docs[i] for i in top]
