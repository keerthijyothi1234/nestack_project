# Nestack PDF Vectorization Pipeline

## 📌 Overview
This project builds a pipeline that:
- Extracts text from a PDF
- Splits text into chunks
- Converts chunks into embeddings
- Stores them in a vector database
- Retrieves relevant chunks based on user query

---

## ⚙️ Setup Instructions

1. Install Python (3.10 recommended)

2. Install dependencies:
pip install -r requirements.txt

---

## ▶️ How to Run

### Step 1: Run ingestion
python ingest.py --file data/document.pdf

### Step 2: Start server
uvicorn server:app --reload

### Step 3: Open API
http://127.0.0.1:8000/docs

---

## 🔍 API Usage

Endpoint:
POST /query

Request body:
{
  "query": "what is this document about",
  "top_k": 3
}

Response:
Returns top matching chunks with page number and score

---

## 🧠 Design Choices

- Chunk size: 500 characters
- Overlap: 50 characters
- Embedding model: sentence-transformers
- Vector database: FAISS

---

## 📂 Output

See `results.json` for sample queries and results.

---

## ✅ Status

Pipeline runs successfully end-to-end without errors.