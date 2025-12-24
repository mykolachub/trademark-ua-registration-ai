import asyncio
import time
from app.services.query_analysis import expand_query
from app.config import settings

async def verify_expansion():
    print("\n--- Verifying Query Expansion ---")
    
    test_queries = [
        "Як зареєструвати торгову марку?",
        "Скільки коштує подача заявки?",
        "Що таке МКТП?"
    ]
    
    for query in test_queries:
        print(f"\nOriginal: {query}")
        start = time.time()
        expanded = await expand_query(query, num_queries=3)
        end = time.time()
        
        print(f"Expanded ({end - start:.2f}s):")
        for i, q in enumerate(expanded):
            print(f"  {i}. {q}")
            
        assert len(expanded) > 1
        assert expanded[0] == query
        
    print("\n✅ Query Expansion verification passed")

if __name__ == "__main__":
    asyncio.run(verify_expansion())
