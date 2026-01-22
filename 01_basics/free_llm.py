from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama

#load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

docs = [
    "Redis is an in-memory data store used as database and cache",
    "RAG stands for Retrieval Augmented Generation",
    "FAISS is a library for efficient similarity search",
]
#embed documents
doc_embeddings = embedding_model.encode(docs)

#create FAISS index
index = faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(np.array(doc_embeddings))

#Retrieve relevant documents
def retrieve(query, k=2):
    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k)
    return [docs[i] for i in indices[0]]

#Generate answer using local LLM
def generate_answer(query):
    context = "\n".join(retrieve(query))
    prompt = f"""
Answer using only the context below:

{context}

Question: {query}
"""
    response = ollama.chat(
        model="gpt-oss:20b",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

print(generate_answer("What is RAG?"))
