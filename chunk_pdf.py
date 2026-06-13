from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

reader = PdfReader("resume.pdf")

all_text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        all_text += page_text + "\n"

print(f"Total CHAR extracted: {len(all_text)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, #this means each poece of text will be roughly 100 character long
    chunk_overlap=50, #this means each chunk shared 50 characters with the next one, as a sentence that gets cut off at the boundary isn't completely lost
)

chunks = splitter.split_text(all_text)

print(f"Number of chunks created: {len(chunks)}")
print("---- FIRST CHUNK----")
print(chunks[0])
print("---- SECOND CHUNK----")
print(chunks[1])