from pypdf import PdfReader
import json

pdf_path = "data/AICTE_Model_Curriculum.pdf"
reader = PdfReader(pdf_path)

chunks = []

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    if not text:
        continue

    paragraphs = text.split("\n")
    current_chunk = ""

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(current_chunk) + len(paragraph) > 800:
            if current_chunk:
                chunks.append({
                    "text": current_chunk,
                    "page": page_number
                })
            current_chunk = paragraph
        else:
            current_chunk += " " + paragraph

    if current_chunk:
        chunks.append({
            "text": current_chunk,
            "page": page_number
        })

with open("data/chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("PDF processing completed!")
print("Total chunks:", len(chunks))