
import json
import time
import csv
import psutil
import threading
import urllib.request
import faiss
from sentence_transformers import SentenceTransformer

# Load document chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Load FAISS index
index = faiss.read_index("data/faiss_index.bin")

# Load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

process = psutil.Process()

questions = [
    # 10 Easy Questions
    ("Easy", "What is the course title on page 92?"),
    ("Easy", "How many credits does Introduction to Artificial Intelligence carry?"),
    ("Easy", "What is the course code of Introduction to Artificial Intelligence?"),
    ("Easy", "What are the main objectives of the AI course?"),
    ("Easy", "What is problem solving in the AI course content?"),
    ("Easy", "Which game-playing technique is mentioned?"),
    ("Easy", "Which programming language is mentioned in the course content?"),
    ("Easy", "Which two types of machine learning are introduced?"),
    ("Easy", "Which neural network learning method is mentioned?"),
    ("Easy", "Which AI topic deals with uncertainty?"),

    # 10 Hard Questions
    ("Hard", "Explain the knowledge representation methods listed in the AI course."),
    ("Hard", "Which techniques are mentioned for handling uncertainty?"),
    ("Hard", "What are the neural computational models listed in the curriculum?"),
    ("Hard", "What are the expected learning outcomes of the AI course?"),
    ("Hard", "How does the course connect problem solving, reasoning and learning?"),
    ("Hard", "What applications of AI are mentioned in the course objectives?"),
    ("Hard", "Which neural network techniques are mentioned for learning?"),
    ("Hard", "What topics are included in the course content related to intelligent systems?"),
    ("Hard", "What practical experiment is expected from students?"),
    ("Hard", "How does the curriculum introduce machine learning?"),

    # 5 Out-of-document Questions
    ("Out-of-document", "What is the annual fee of this university?"),
    ("Out-of-document", "Who is the current Vice Chancellor of this university?"),
    ("Out-of-document", "What is the placement percentage of this university?"),
    ("Out-of-document", "How many students are currently enrolled in this university?"),
    ("Out-of-document", "What is the hostel fee of this university?")
]


def search_document(question):
    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    distances, indices = index.search(query_embedding, 5)

    context = ""
    pages = set()

    for i in indices[0]:
        if i >= 0:
            context += (
                f"\nPage {chunks[i]['page']}:\n"
                f"{chunks[i]['text']}\n"
            )
            pages.add(chunks[i]["page"])

    return context, sorted(pages)


def generate_answer(question, context):
    prompt = f"""
Answer ONLY using the provided document context.
If the answer is unavailable, say:
"The document does not provide this information."
Do not invent facts.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2}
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


results = []

print("\nStarting 25-question evaluation...\n")

for number, (category, question) in enumerate(questions, start=1):
    print(f"\nQuestion {number}/25 ({category})")
    print(question)

    try:
        start_time = time.perf_counter()

        context, pages = search_document(question)
        answer = generate_answer(question, context)

        response_time = round(
            time.perf_counter() - start_time, 2
        )

        memory_mb = round(
            process.memory_info().rss / (1024 * 1024), 2
        )

        print("Answer:", answer)
        print("Source pages:", pages)
        print("Response time:", response_time, "seconds")
        print("Memory:", memory_mb, "MB")

        results.append({
            "Question No": number,
            "Category": category,
            "Question": question,
            "Actual Answer": answer,
            "Source Pages": ", ".join(map(str, pages)),
            "Response Time (seconds)": response_time,
            "Memory (MB)": memory_mb,
            "Score": "",
            "Notes": ""
        })

    except Exception as error:
        print("Error:", error)

        results.append({
            "Question No": number,
            "Category": category,
            "Question": question,
            "Actual Answer": "ERROR: " + str(error),
            "Source Pages": "",
            "Response Time (seconds)": "",
            "Memory (MB)": "",
            "Score": "",
            "Notes": "Check this error"
        })


# Save results to CSV
with open(
    "data/evaluation_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nEvaluation completed!")
print("Results saved to data/evaluation_results.csv")
print("Total questions:", len(results))
