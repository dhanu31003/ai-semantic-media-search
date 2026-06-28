import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import numpy as np
from tqdm import tqdm

# ==========================================
# 1. HARDWARE & MODEL INITIALIZATION
# ==========================================
print("Checking hardware availability...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(True if device == "cuda" else False)
print(f"Using device: {device.upper()}")

# Using a high-quality, dense retrieval model (768-dimensional space)
MODEL_NAME = "BAAI/bge-base-en-v1.5"
print(f"Loading transformer model '{MODEL_NAME}'...")
model = SentenceTransformer(MODEL_NAME, device=device)

# ==========================================
# 2. LOCAL VECTOR DATABASE STORAGE SETUP
# ==========================================
COLLECTION_NAME = "media_catalog"
VECTOR_DIMENSION = 768  # BGE-base-en-v1.5 outputs 768 dimensions

print("Initializing local storage engine...")
# Native disk-backed storage without needing external Docker containers
client = QdrantClient(path="./local_qdrant_db")

# Recreate collection cleanly for initialization phase
if client.collection_exists(collection_name=COLLECTION_NAME):
    print(f"Collection '{COLLECTION_NAME}' exists. Re-creating...")
    client.delete_collection(collection_name=COLLECTION_NAME)

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=VECTOR_DIMENSION, distance=Distance.COSINE),
)
print(f"Collection '{COLLECTION_NAME}' created successfully.")

# ==========================================
# 3. SAMPLE DATASET & EMBEDDING PIPELINE
# ==========================================
# Mock media catalog demonstrating vague conceptual descriptions
sample_media = [
    {
        "id": 1,
        "title": "Inception",
        "type": "Movie",
        "description": "A skilled thief steals corporate secrets through the use of dream-sharing technology. A mind-bending heist inside layered subconscious realities."
    },
    {
        "id": 2,
        "title": "Interstellar",
        "type": "Movie",
        "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival. Heavy focus on space-time relativity, black holes, and dusty futures."
    },
    {
        "id": 3,
        "title": "The Conjuring",
        "type": "Movie",
        "description": "Paranormal investigators work to help a family terrorized by a dark presence in their farmhouse. Classic haunted house jumpscares and demonic entities."
    },
    {
        "id": 4,
        "title": "Ted Lasso",
        "type": "TV Show",
        "description": "An American football coach moves to the UK to manage a struggling British soccer team. An incredibly wholesome, feel-good comedy drama about sportsmanship."
    }
]

print("\nGenerating embeddings and upserting points...")
points = []

for item in tqdm(sample_media):
    # Combine structural fields to maximize contextual information density
    text_to_encode = f"Title: {item['title']}. Type: {item['type']}. Description: {item['description']}"
    
    # Generate embedding vector
    embedding = model.encode(text_to_encode, convert_to_numpy=True).tolist()
    
    # Construct structural point format for storage
    point = PointStruct(
        id=item["id"],
        vector=embedding,
        payload={
            "title": item["title"],
            "type": item["type"],
            "description": item["description"]
        }
    )
    points.append(point)

# Perform batch upload to the local storage engine
client.upsert(collection_name=COLLECTION_NAME, points=points)
print("Data storage setup complete.")

# ==========================================
# 4. VERIFICATION QUERY ENGINE
# ==========================================
def semantic_search(query_text: str, top_k: int = 2):
    print(f"\nSearching for: '{query_text}'")
    # Encode the natural language query into the same vector space
    query_vector = model.encode(query_text, convert_to_numpy=True).tolist()

    # Execute vector search via the new query_points API
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,  # Note: argument is now 'query', not 'query_vector'
        limit=top_k
    ).points
    
    for hit in search_results:
        print(f" -> Match: {hit.payload['title']} ({hit.payload['type']}) | Score: {hit.score:.4f}")
        print(f"    Summary: {hit.payload['description'][:90]}...")

# Run verification tests with vague conceptual language
semantic_search("Something scary involving ghosts and a haunted house")
semantic_search("A wholesome feel good sports show to cheer me up")