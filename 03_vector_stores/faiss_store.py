import faiss
import numpy as np

class FaissStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []

    def add(self, embeddings, texts):
        self.index.add(np.array(embeddings).astype("float32"))
        self.texts.extend(texts)

    def search(self, query_emb, k=5):
        D, I = self.index.search(
            np.array([query_emb]).astype("float32"), k
        )
        return [self.texts[i] for i in I[0]]
