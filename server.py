from fastapi import FastAPI
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

app = FastAPI()

model = SentenceTransformer('all-MiniLM-L6-v2')

index = faiss.read_index("data/faiss.index")

with open("data/chunks.pkl", "rb") as f:
    metadata = pickle.load(f)

@app.post("/query")
def query(data: dict):
    query_text = data["query"]
    top_k = data.get("top_k", 3)

    query_embedding = model.encode([query_text])
    distances, indices = index.search(np.array(query_embedding), top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "chunk_text": metadata[idx]["text"],
            "page_number": metadata[idx]["page"],
            "score": float(distances[0][i])
        })

    return results