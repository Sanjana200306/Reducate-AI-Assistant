from pypdf import PdfReader

pdf_path = "data/AICTE_Model_Curriculum.pdf"

reader = PdfReader(pdf_path)

print("Total pages:", len(reader.pages))

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    if text:
        print(f"\n--- Page {page_number} ---")
        print(text[:500])