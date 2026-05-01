import pdfplumber
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import argparse

model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_text(pdf_path):
    data = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                data.append((i+1, text))
    return data

def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def main(file_path):
    pages = extract_text(file_path)

    all_chunks = []
    metadata = []

    for page_num, text in pages:
        chunks = chunk_text(text)
        for chunk in chunks:
            all_chunks.append(chunk)
            metadata.append({
                "text": chunk,
                "page": page_num
            })

    embeddings = model.encode(all_chunks)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, "data/faiss.index")

    with open("data/chunks.pkl", "wb") as f:
        pickle.dump(metadata, f)

    print("✅ Ingestion completed successfully")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()

    main(args.file)