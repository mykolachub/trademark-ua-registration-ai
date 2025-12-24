"""
Сервіс для роботи з Qdrant векторною базою даних
"""
from typing import List, Optional, Dict, Any
from uuid import UUID, uuid4
import asyncio
import time

from app.config import settings
from app.services.chunking import Chunk


class QdrantService:
    """Сервіс для роботи з Qdrant"""
    
    def __init__(self):
        """Ініціалізація Qdrant клієнта"""
        try:
            from qdrant_client import AsyncQdrantClient
            from qdrant_client.models import (
                Distance,
                VectorParams,
                PointStruct,
                CollectionStatus
            )
            
            self.client = AsyncQdrantClient(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                timeout=settings.qdrant_timeout
            )
            self.collection_name = settings.qdrant_collection_name
            self.batch_size = settings.qdrant_batch_size
            self.Distance = Distance
            self.VectorParams = VectorParams
            self.PointStruct = PointStruct
            self.CollectionStatus = CollectionStatus
            
        except ImportError:
            raise ImportError(
                "Бібліотека qdrant-client не встановлена. "
                "Встановіть: pip install qdrant-client"
            )
    
    async def check_connection(self):
        """Перевіряє з'єднання з Qdrant"""
        try:
            await self.client.get_collections()
            print(f"Підключено до Qdrant на {settings.qdrant_host}:{settings.qdrant_port}")
        except Exception as e:
            print(f"Попередження: Не вдалося підключитися до Qdrant: {str(e)}")
            print(f"Перевірте чи Qdrant запущений: docker-compose up -d")

    def get_collection_name_for_model(self, embedding_model: str) -> str:
        """
        Генерує назву колекції на основі embedding моделі
        """
        safe_model_name = embedding_model.replace("/", "_").replace(" ", "_").replace("-", "_")
        return f"{settings.qdrant_collection_name}_{safe_model_name}"
    
    async def ensure_collection_exists(self, vector_size: int, collection_name: str = None):
        """
        Створює колекцію якщо вона не існує (асинхронно)
        """
        if collection_name is None:
            collection_name = self.collection_name
        
        try:
            try:
                collection_info = await self.client.get_collection(collection_name)
                existing_size = collection_info.config.params.vectors.size
                
                if existing_size != vector_size:
                    raise ValueError(
                        f"Розмірність векторів не співпадає для колекції {collection_name}. "
                        f"Очікується {vector_size}, але колекція має {existing_size}"
                    )
                print(f"Колекція {collection_name} вже існує")
                return
                
            except Exception as get_error:
                error_str = str(get_error)
                if "404" in error_str or "Not Found" in error_str or "not found" in error_str.lower():
                    print(f"Колекція {collection_name} не знайдена, створюємо нову...")
                else:
                    print(f"Помилка при перевірці колекції {collection_name}: {error_str}, спробуємо створити...")
            
            try:
                await self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=self.VectorParams(
                        size=vector_size,
                        distance=self.Distance.COSINE
                    )
                )
                print(f"Успішно створено колекцію {collection_name}")
            except Exception as create_error:
                error_str = str(create_error)
                if "invalid" in error_str.lower() or "bad request" in error_str.lower():
                    raise ValueError(
                        f"Невірна назва колекції: {collection_name}. "
                        f"Qdrant не підтримує спеціальні символи (/, -, пробіли) в назвах колекцій."
                    )
                elif "404" in error_str or "Not Found" in error_str or "connection" in error_str.lower():
                    raise ValueError(
                        f"Не вдалося створити колекцію {collection_name}. "
                        f"Перевірте чи Qdrant сервер запущений."
                    )
                else:
                    raise ValueError(f"Помилка створення колекції {collection_name}: {error_str}")
            
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Несподівана помилка при роботі з колекцією {collection_name}: {str(e)}")
    
    async def store_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
        collection_name: str = None,
        max_retries: int = 3
    ) -> List[UUID]:
        """
        Зберігає чанки з їх embeddings в Qdrant з батчінгом та retry логікою (асинхронно)
        """
        if collection_name is None:
            collection_name = self.collection_name
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Кількість чанків ({len(chunks)}) не співпадає "
                f"з кількістю embeddings ({len(embeddings)})"
            )
        
        all_point_ids = []
        total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size
        
        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i:i + self.batch_size]
            batch_embeddings = embeddings[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1
            
            points = []
            point_ids = []
            
            for chunk, embedding in zip(batch_chunks, batch_embeddings):
                point_id = uuid4()
                point_ids.append(point_id)
                
                payload = {
                    "content": chunk.content,
                    "start_index": chunk.start_index,
                    "end_index": chunk.end_index,
                    **chunk.metadata
                }
                
                point = self.PointStruct(
                    id=str(point_id),
                    vector=embedding,
                    payload=payload
                )
                points.append(point)
            
            if total_batches > 1:
                print(f"Збереження батчу {batch_num}/{total_batches} ({len(points)} точок) в Qdrant...")
            
            success = False
            last_error = None
            
            for attempt in range(1, max_retries + 1):
                try:
                    await self.client.upsert(
                        collection_name=collection_name,
                        points=points,
                        wait=True
                    )
                    all_point_ids.extend(point_ids)
                    success = True
                    break
                    
                except Exception as e:
                    last_error = e
                    if attempt < max_retries:
                        wait_time = attempt * 2
                        print(f"Помилка збереження батчу {batch_num} (спроба {attempt}/{max_retries}): {str(e)}")
                        print(f"Повторна спроба через {wait_time} секунд...")
                        await asyncio.sleep(wait_time)
                    else:
                        print(f"Не вдалося зберегти батч {batch_num} після {max_retries} спроб")
            
            if not success:
                raise ValueError(
                    f"Помилка збереження батчу {batch_num}/{total_batches} в Qdrant після {max_retries} спроб: {str(last_error)}"
                )
            
            if i + self.batch_size < len(chunks):
                await asyncio.sleep(0.1)
        
        if total_batches > 1:
            print(f"Успішно збережено всі {total_batches} батчів. Всього точок: {len(all_point_ids)}")
        
        return all_point_ids
    
    async def search_similar(
        self,
        query_embedding: List[float],
        collection_name: str = None,
        limit: int = 5,
        score_threshold: float = 0.6,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Шукає схожі документи в Qdrant (асинхронно)
        """
        if collection_name is None:
            collection_name = self.collection_name
            
        try:
            search_response = await self.client.query_points(
                collection_name=collection_name,
                query=query_embedding,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=None
            )
            search_result = search_response.points
            
            results = []
            for point in search_result:
                payload = point.payload
                
                results.append({
                    "id": point.id,
                    "score": point.score,
                    "content": payload.get("content", ""),
                    "filename": payload.get("filename", "Unknown"),
                    "start_index": payload.get("start_index", 0),
                    "end_index": payload.get("end_index", 0),
                    "metadata": {
                        k: v for k, v in payload.items() 
                        if k not in ["content", "filename", "start_index", "end_index"]
                    }
                })
            
            return results
        except Exception as e:
            raise ValueError(f"Помилка пошуку в Qdrant: {str(e)}")
    
    async def get_collection_info(self) -> Dict[str, Any]:
        """
        Отримує інформацію про колекцію (асинхронно)
        """
        try:
            info = await self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "vectors_count": info.points_count,
                "vector_size": info.config.params.vectors.size,
                "distance": info.config.params.vectors.distance.name
            }
        except Exception as e:
            raise ValueError(f"Помилка отримання інформації про колекцію: {str(e)}")


# Глобальний екземпляр сервісу
_qdrant_service: Optional[QdrantService] = None


def get_qdrant_service() -> QdrantService:
    """Отримує глобальний екземпляр QdrantService"""
    global _qdrant_service
    if _qdrant_service is None:
        _qdrant_service = QdrantService()
    return _qdrant_service

