import time
import psutil
import threading
import json
import pickle
import faiss
import urllib.request
import urllib.error
from sentence_transformers import SentenceTransformer

# 1. Load PDF chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 2. Load FAISS index
index = faiss.read_index("data/faiss_index.bin")

# 3. Load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Ollama model details
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def search_document(question):
    # Convert question into embedding
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    # Find top 3 relevant chunks
    distances, indices = index.search(query_embedding, 3)

    context = ""
    source_pages = set()

    for i in indices[0]:
        if i < 0:
            continue

        chunk = chunks[i]
        context += (
            f"\nPage {chunk['page']}:\n{chunk['text']}\n"
        )
        source_pages.add(chunk["page"])

    return context, sorted(source_pages)


def generate_answer(question, context):
    prompt = f"""
You are a document-based question answering assistant.

Answer the question ONLY using the information in the
provided document context.

If the answer is not available in the context, clearly say:
"The document does not provide this information."

Do not invent facts or use outside knowledge.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

Give a clear and simple answer.
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2
        }
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["response"]

# Performance monitoring
process = psutil.Process()

def get_memory_usage():
    memory_mb = process.memory_info().rss / (1024 * 1024)
    return round(memory_mb, 2)


# Peak memory monitoring
peak_memory = 0
monitoring = False

def monitor_memory():
    global peak_memory

    while monitoring:
        current_memory = get_memory_usage()

        if current_memory > peak_memory:
            peak_memory = current_memory

        time.sleep(0.1)


# 5. Ask questions
print("\nAICTE Document Assistant is ready!")

while True:
    question = input("\nAsk your question (or type exit): ")

    if question.lower().strip() == "exit":
        print("Assistant stopped.")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    try:
        # Start performance monitoring
        peak_memory = get_memory_usage()
        monitoring = True

        memory_thread = threading.Thread(
            target=monitor_memory,
            daemon=True
        )
        memory_thread.start()

        start_time = time.perf_counter()

        # Search relevant PDF content
        context, pages = search_document(question)

        print("\nGenerating answer...")

        # Generate answer using Ollama
        answer = generate_answer(question, context)

        end_time = time.perf_counter()

        # Stop memory monitoring
        monitoring = False
        memory_thread.join()

        response_time = round(end_time - start_time, 2)

        # Display answer
        print("\nANSWER:")
        print(answer)

        print("\nSOURCE PAGES:", pages)

        # Display performance metrics
        print("\n--- PERFORMANCE METRICS ---")
        print("Response Time:", response_time, "seconds")
        print("Peak Memory Usage:", round(peak_memory, 2), "MB")

    except urllib.error.URLError:
        monitoring = False
        print("\nOllama is not responding. Please make sure Ollama is running.")

    except Exception as error:
        monitoring = False
        print("\nSomething went wrong:", error)

