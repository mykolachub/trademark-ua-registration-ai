import asyncio
import time
import os
from app.services.embeddings import get_embedding_service
from app.services.vector_db import get_qdrant_service
from app.services.llm import get_llm_service
from app.config import settings

async def verify_embeddings():
    print("\n--- Verifying Embeddings ---")
    service = get_embedding_service()
    texts = ["Hello world", "This is a test", "Async python is great"]
    
    start = time.time()
    embeddings = await service.generate_embeddings(texts)
    end = time.time()
    
    print(f"Generated {len(embeddings)} embeddings in {end - start:.4f}s")
    assert len(embeddings) == 3
    assert len(embeddings[0]) > 0
    print("✅ Embeddings verification passed")
    return embeddings[0]

async def verify_qdrant(embedding):
    print("\n--- Verifying Qdrant ---")
    service = get_qdrant_service()
    
    # Check connection
    await service.check_connection()
    
    # Search (even if empty, just to check no errors)
    try:
        results = await service.search_similar(
            query_embedding=embedding,
            collection_name="test_collection",
            limit=1
        )
        print(f"Search executed successfully. Found {len(results)} results.")
    except Exception as e:
        print(f"Search failed (expected if collection doesn't exist): {e}")
        
    print("✅ Qdrant verification passed (connection check)")

async def verify_llm():
    print("\n--- Verifying LLM ---")
    service = get_llm_service()
    
    start = time.time()
    response = await service.generate("Say 'Hello' in Ukrainian", stream=False)
    end = time.time()
    
    print(f"LLM Response: {response}")
    print(f"Generated in {end - start:.4f}s")
    assert len(response) > 0
    print("✅ LLM verification passed")

async def main():
    print("Starting Async Verification...")
    
    try:
        embedding = await verify_embeddings()
        await verify_qdrant(embedding)
        await verify_llm()
        
        print("\n🎉 ALL VERIFICATIONS PASSED!")
    except Exception as e:
        print(f"\n❌ VERIFICATION FAILED: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Set env vars if needed (assuming .env is loaded or vars are present)
    # os.environ["OPENAI_API_KEY"] = "..." 
    asyncio.run(main())
