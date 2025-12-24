import asyncio
from qdrant_client import AsyncQdrantClient
import qdrant_client

async def main():
    try:
        # print(f"Qdrant Client Version: {qdrant_client.__version__}")
        client = AsyncQdrantClient(location=":memory:")
        print(f"Client type: {type(client)}")
        
        # Create collection
        from qdrant_client.models import VectorParams, Distance
        await client.create_collection(
            collection_name="test",
            vectors_config=VectorParams(size=4, distance=Distance.COSINE)
        )
        
        # Search with query_points
        try:
            results = await client.query_points(
                collection_name="test",
                query=[0.1, 0.2, 0.3, 0.4],
                limit=5,
                score_threshold=0.5,
                query_filter=None
            )
            print(f"Query points successful. Result type: {type(results)}")
            print(f"Points: {results.points}")
        except Exception as e:
            print(f"Query points error: {e}")
            
    except Exception as e:
        print(f"Setup error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
