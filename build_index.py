import json
import pickle
import faiss
from sentence_transformers import SentenceTransformer

# Load PDF chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract text
texts = [chunk["text"] for chunk in chunks]

# Generate embeddings
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True
)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index
faiss.write_index(index, "data/faiss_index.bin")

# Save chunks
with open("data/chunks.pkl", "wb") as file:
    pickle.dump(chunks, file)

print("FAISS index created successfully!")
print("Total indexed chunks:", index.ntotal)