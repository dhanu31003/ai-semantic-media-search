import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

# ==========================================
# 1. INITIALIZE RESOURCES
# ==========================================
MODEL_NAME = "BAAI/bge-base-en-v1.5"
COLLECTION_NAME = "media_catalog"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading Model on: {device.upper()}")

model = SentenceTransformer(MODEL_NAME, device=device)
client = QdrantClient(path="./local_qdrant_db")

# ==========================================
# 2. HYBRID QUERY ENGINE
# ==========================================
def execute_hybrid_search(
    query_text: str, 
    genre_filter: str = None, 
    min_year: int = None, 
    top_k: int = 3
):
    print(f"\n[{'HYBRID' if genre_filter or min_year else 'SEMANTIC'} SEARCH]")
    print(f"Query: '{query_text}'")
    
    # Step 1: Encode the natural language query into a dense vector
    query_vector = model.encode(query_text, convert_to_numpy=True).tolist()
    
    # Step 2: Dynamically construct hard metadata filters
    must_conditions = []
    
    if genre_filter:
        print(f" -> Strict Filter applied: Genre == {genre_filter}")
        must_conditions.append(
            FieldCondition(
                key="genre", 
                match=MatchValue(value=genre_filter)
            )
        )
        
    if min_year:
        print(f" -> Strict Filter applied: Release Year >= {min_year}")
        must_conditions.append(
            FieldCondition(
                key="release_year", 
                range=Range(gte=min_year)
            )
        )
        
    # Compile conditions into a Qdrant Filter object
    query_filter = Filter(must=must_conditions) if must_conditions else None

    # Step 3: Execute the optimized query using Qdrant's new API
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k
    ).points
    
    # Step 4: Display results with safe fallbacks for mixed schemas
    if not search_results:
        print("    No matches found matching both semantic context and filters.")
        return

    for rank, hit in enumerate(search_results, 1):
        # Use .get() to safely handle older records that might not have these fields
        title = hit.payload.get('title', 'Unknown Title')
        year = hit.payload.get('release_year', 'N/A')
        
        # Fallback: If 'genre' is missing, try 'type' (from Phase 1 data)
        genre = hit.payload.get('genre', hit.payload.get('type', 'Unknown Genre'))
        
        # Fallback: If 'overview' is missing, try 'description' (from Phase 1 data)
        overview = hit.payload.get('overview', hit.payload.get('description', 'No description available.'))
        
        print(f"\n  {rank}. {title} (Year: {year})")
        print(f"     Genre:  {genre}")
        print(f"     Score:  {hit.score:.4f} (Cosine Similarity)")
        print(f"     Overview: {overview[:120]}...")

# ==========================================
# 3. RUNNING TEST QUERIES
# ==========================================
if __name__ == "__main__":
    # Test 1: Pure semantic search (No hard filters)
    execute_hybrid_search(
        query_text="A suspenseful story about space travelers dealing with danger",
        top_k=2
    )
    
    # Test 2: Hybrid search (Semantics + Specific Genre)
    execute_hybrid_search(
        query_text="A suspenseful story about space travelers dealing with danger",
        genre_filter="Sci-Fi",
        top_k=2
    )

    # Test 3: Complex Hybrid search (Semantics + Genre + Release Year)
    execute_hybrid_search(
        query_text="Mind-bending anomalies in space",
        genre_filter="Sci-Fi",
        min_year=2020,
        top_k=2
    )
    
    # Cleanly close the database connection to prevent Python shutdown warnings
    client.close()