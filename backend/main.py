from dotenv import load_dotenv
import os
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File
import faiss
import numpy as np

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()

documents = []  # 临时内存存储（MVP 用）

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8")

    embedding = get_embedding(text)
    index.add(np.array([embedding]).astype("float32"))
    chunks.append(text)

    return {"message": "uploaded"}

client = OpenAI()

def get_embedding(text: str):
    res = client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )
    return res.data[0].embedding

@app.get("/embed_test")
def embed_test():
    vec = get_embedding("hello medical world")
    return {"vector_length": len(vec)}

DIM = 3072
index = faiss.IndexFlatL2(DIM)
chunks = []

from fastapi import Body

@app.post("/ask")
def ask(question: str = Body(..., embed=True)):
    q_embedding = get_embedding(question)

    D, I = index.search(
        np.array([q_embedding]).astype("float32"),
        k=1
    )
    context = chunks[I[0][0]]

    prompt = f"""
You are a medical assistant.
Answer ONLY based on the following content.
Do NOT provide diagnosis.

Content:
{context}

Question:
{question}
"""

    res = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return {"answer": res.choices[0].message.content}
