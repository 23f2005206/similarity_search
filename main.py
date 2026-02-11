import os
import numpy as np
from typing import List
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()

# --- SECURE CONFIGURATION ---
# Railway will provide this via its "Variables" tab
AIPIPE_TOKEN = os.getenv("AIPIPE_TOKEN")

client = OpenAI(
    base_url="https://aipipe.org/openai/v1", 
    api_key=AIPIPE_TOKEN
)

# --- CORS SETUP ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# --- MODELS ---
class SearchRequest(BaseModel):
    docs: List[str]
    query: str

# --- MATH LOGIC ---
def get_cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    dot_product = np.dot(vec1, vec2)
    norm_a = np.linalg.norm(vec1)
    norm_b = np.linalg.norm(vec2)
    # Add a tiny value to prevent division by zero
    return dot_product / (norm_a * norm_b + 1e-9)

# --- ENDPOINT ---
@app.post("/similarity")
async def similarity_search(request: SearchRequest):
    # 1. Combine all text to get embeddings in one efficient API call
    all_texts = request.docs + [request.query]
    
    response = client.embeddings.create(
        input=all_texts,
        model="text-embedding-3-small"
    )
    
    # 2. Extract vectors
    embeddings = [item.embedding for item in response.data]
    doc_embeddings = embeddings[:-1]
    query_embedding = embeddings[-1]
    
    # 3. Calculate scores
    results = []
    for i, doc_vec in enumerate(doc_embeddings):
        score = get_cosine_similarity(query_embedding, doc_vec)
        results.append({
            "content": request.docs[i],
            "score": score
        })
    
    # 4. Sort and return Top 3
    # We sort by 'score' in descending order (highest similarity first)
    results.sort(key=lambda x: x["score"], reverse=True)
    top_matches = [item["content"] for item in results[:3]]
    
    return {"matches": top_matches}