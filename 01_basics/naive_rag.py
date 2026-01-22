from openai import OpenAI
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
load_dotenv()

#create OpenAI client
client = OpenAI(api_key="your_api_key_here")

#define documents
documents = ["Redis is an in-memory data store used as database and cache",
    "RAG stands for Retrieval Augmented Generation",
    "FAISS is a library for efficient similarity search",
]

#convert doc text to embeddings
def embed(text):
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return np.array(resp.data[0].embedding)

#embed all documents
doc_embeddings = np.array([embed(doc) for doc in documents])

#retrieve relevant documents based on query
def retrieve(query, k=2):
    query_embedding = embed(query).reshape(1, -1)
    similarities = cosine_similarity(query_embedding, doc_embeddings).flatten()
    top_k_indices = similarities.argsort()[-k:][::-1]
    return [documents[i] for i in top_k_indices]

#Generate answers using reteived context
def generate_answer(query):
    context = "\n".join(retrieve(query))
    prompt = f"""Answer using only this context:{context} Question: {query}"""
    
    #call LLM to generate answer
    resp = client.responses.create(
    model="gpt-4.1-mini",
    input=prompt)
    print(generate_answer("What is RAG?"))


