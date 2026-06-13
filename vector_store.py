from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

reader = PdfReader("resume.pdf")

all_text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        all_text += page_text + "\n"

print(f"Total CHAR extracted : {len(all_text)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=50,
)
chunks =splitter.split_text(all_text)
print(f"Number of chnks created: {len(chunks)}")

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)
print(f"Shape of embeddings array: {embeddings.shape}")

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(name="pdf_chunks")

ids = [str(i) for i in range(len(chunks))]

collection.add(
    ids=ids,
    embeddings=embeddings.tolist(),
    documents=chunks
)

print(f"Successfully added {len(chunks)} chunks to chromadb")
print(f"Total items in collections: {collection.count()}")