from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

reader = PdfReader("resume.pdf")

all_text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        all_text +=page_text + "\n"

print(f"Total CHAR extracted: {len(all_text)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=50,
)
chunks = splitter.split_text(all_text)
print("Loading embedding model... (this may take a minute ths first time)")
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

print(f"Shape of embedding array: {embeddings.shape}")
print("----FIRST EMBEDDING VECTOR (first 10 numbers----)")
print(embeddings[0][:10])