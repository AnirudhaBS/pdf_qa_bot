
from pypdf import PdfReader

reader = PdfReader("resume.pdf")

all_text = ""

for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        all_text += page_text + "\n"


print(f"Total CHAR extracted: {len(all_text)}")
print("---- FIRST 500 CHAR ----")
print(all_text[:500])
