from sentence_transformers import SentenceTransformer
import chromadb


client = chromadb.PersistentClient(path="./chroma_db")
collections = client.get_or_create_collection(name="pdf_chunks")

model = SentenceTransformer("all-MiniLM-L6-v2")

question ="What are this peron's skills?"
question_embedding = model.encode([question])

result = collections.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

print(f"Question: {question}\n")
print("---- TOP 3 relevant chunks ----")
for i, doc in enumerate (result["documents"][0]):
    print(f"\n[Chunk{i+1}]")
    print(doc)