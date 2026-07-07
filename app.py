#Step 1: Extracting the text from pdf
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
reader = PdfReader("sample.pdf")
text = ""
for page in reader.pages:
    text+=page.extract_text()
print(text[:1000])

#Step 2: Chunking(diving the text)
chunk_size = 500
chunks = []
for i in range(0,len(text),chunk_size):
    chunk = text[i:i+chunk_size]
    chunks.append(chunk)
print("Number of chunks: ",len(chunks))
print("First Chunk: ",chunks[0])

#Step 3: Converting chunks into embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(chunks)
print("No of embeddings: ",len(emb))
print("Dimensions of one embedding: ",len(emb[0]))
print(emb[0][:10])

#Step 4: Store embeddings in vector db(Faiss)
dim = emb.shape[1]
ind = faiss.IndexFlatL2(dim)
ind.add(np.array(emb))
print("No of vectors: ",ind.ntotal)

#Step 5: Semantic search
query = "When is Graduation Day?"
query_emb = model.encode([query])
dis,indices = ind.search(np.array(query_emb),k=2)
print("Query: ",query)
print("\nMost Relevant Chunks: ")
for i in indices[0]:
    print(chunks[i])

#Step 6: Send context to LLama
context = ""
for idx in indices[0]:
    context+=chunks[idx]+"\n"
prompt = f"""
Answer the question only using the provided context.

Context:
{context}

Question:
{query}

Answer:
"""
response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nFinal Answer:\n")
print(response["message"]["content"])