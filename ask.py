# import os
# from dotenv import load_dotenv
# from sentence_transformers import SentenceTransformer
# import chromadb
# from huggingface_hub import InferenceClient

# load_dotenv()
# hf_token = os.getenv("HF_TOKEN")

# client = chromadb.PersistentClient(path="./chroma_db")
# collection =client.get_or_create_collection(name="pdf_chunks")

# model = SentenceTransformer("all-MiniLM-L6-v2")

# question = "what are this person's technical skills?"
# question_embedding = model.encode([question])

# results = collection.query(
#     query_embeddings=question_embedding.tolist(),
#     n_results=3
# )

# retrieved_chunks = results["documents"][0]
# context = "\n\n".join(retrieved_chunks)

# print("---- Context Being sent to LLM ----")
# print(context)
# print("\n")

# prompt = f"""ANswer the question based only on the context below. If the answer isn't in the context, say "I don't know based on the provided document."
# Context:
# {context}

# Question: {question}

# Answer : """

# hf_client = InferenceClient(provider="auto", token=hf_token)

# response = hf_client.chat_completion(
#     #model="meta-llama/Llama-3.2-3B-Instruct",
#     model="Qwen/Qwen2.5-1.5B-Instruct",
#    # model="mistralai/Mistral-7B-Instruct-v0.2",
#    #model="HuggingFaceH4/zephyr-7b-beta",
#     messages=[{"role": "user","content": prompt}],
#     max_tokens=200
# )

# print("---- LLM Answer ----")
# print(response.choices[0].message.content)

import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
from huggingface_hub import InferenceClient

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="pdf_chunks")

model = SentenceTransformer("all-MiniLM-L6-v2")

question = "What are this person's technical skills?"
question_embedding = model.encode([question])

results = collection.query(
    query_embeddings=question_embedding.tolist(),
    n_results=3
)

retrieved_chunks = results["documents"][0]
context = "\n\n".join(retrieved_chunks)

print("---- CONTEXT BEING SENT TO LLM ----")
print(context)
print("\n")

prompt = f"""Answer the question based only on the context below. 
If the answer isn't in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:"""

hf_client = InferenceClient(provider="auto", token=hf_token)

response = hf_client.chat_completion(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": prompt}],
    max_tokens=200
)

print("---- LLM ANSWER ----")
print(response.choices[0].message.content)
