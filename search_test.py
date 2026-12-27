import json
import faiss
from sentence_transformers import SentenceTransformer

# Load chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load FAISS index
index = faiss.read_index("data/faiss_index.bin")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Ask a question
question = input("Enter your question: ")

# Convert question into embedding
query_embedding = model.encode(
    [question],
    convert_to_numpy=True
)

# Search relevant chunks
distances, indices = index.search(query_embedding, 3)

print("\nRelevant information from AICTE PDF:\n")

for i in indices[0]:
    chunk = chunks[i]

    print("Page:", chunk["page"])
    print("Text:", chunk["text"])
    print("-" * 60)