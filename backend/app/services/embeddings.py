"""
Сервіс для генерації embeddings з підтримкою різних провайдерів
"""
from abc import ABC, abstractmethod
from typing import List
import numpy as np
import asyncio
import time

from app.config import settings


class EmbeddingProvider(ABC):
    """Абстрактний клас для провайдерів embeddings"""
    
    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Повертає розмірність векторів embeddings"""
        pass
    
    @abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Генерує embeddings для списку текстів (асинхронно)
        
        Args:
            texts: Список текстів для обробки
            
        Returns:
            Список векторів embeddings
        """
        pass


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Провайдер embeddings від OpenAI"""
    
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        """
        Ініціалізація OpenAI провайдера
        
        Args:
            api_key: API ключ OpenAI
            model: Назва моделі (text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002)
        """
        try:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(api_key=api_key)
            self.model = model
            
            # Розмірності для різних моделей
            self._dimensions_map = {
                "text-embedding-ada-002": 1536,
                "text-embedding-3-small": 1536,
                "text-embedding-3-large": 3072,
            }
        except ImportError:
            raise ImportError(
                "Бібліотека openai не встановлена. Встановіть: pip install openai"
            )
    
    def get_embedding_dimension(self) -> int:
        """Повертає розмірність для поточної моделі"""
        return self._dimensions_map.get(self.model, 1536)
    
    def _validate_and_clean_text(self, text: str, max_length: int = 8000) -> str:
        """
        Валідує та очищає текст перед відправкою до OpenAI
        
        Args:
            text: Текст для валідації
            max_length: Максимальна довжина тексту (приблизно 8000 символів = ~6000 токенів)
            
        Returns:
            Очищений текст
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Видаляємо зайві пробіли та переноси
        text = text.strip()
        
        # Обрізаємо якщо занадто довгий
        if len(text) > max_length:
            text = text[:max_length]
            # Намагаємося обрізати на межі речення
            last_period = text.rfind('.')
            last_newline = text.rfind('\n')
            cut_point = max(last_period, last_newline)
            if cut_point > max_length * 0.8:  # Якщо знайшли розумну точку обрізання
                text = text[:cut_point + 1]
        
        return text
    
    async def _process_batch(self, batch: List[str], batch_num: int) -> List[List[float]]:
        """Обробляє один батч текстів"""
        try:
            # Додаткова перевірка перед відправкою
            valid_batch = []
            for text in batch:
                if text and isinstance(text, str) and len(text.strip()) > 0:
                    valid_batch.append(text)
            
            if not valid_batch:
                return []
            
            response = await self.client.embeddings.create(
                model=self.model,
                input=valid_batch
            )
            
            return [item.embedding for item in response.data]
            
        except Exception as e:
            print(f"Помилка в батчі {batch_num}: {str(e)}")
            raise ValueError(f"Помилка генерації embeddings для батчу {batch_num}: {str(e)}")

    async def generate_embeddings(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """
        Генерує embeddings через OpenAI API з паралельним батчінгом
        """
        if not texts:
            return []
        
        # Валідуємо та очищаємо всі тексти
        cleaned_texts = []
        for text in texts:
            cleaned = self._validate_and_clean_text(text)
            if cleaned:
                cleaned_texts.append(cleaned)
        
        if not cleaned_texts:
            return [] # Повертаємо пустий список замість помилки, якщо всі тексти невалідні
        
        # Розбиваємо на батчі
        batches = []
        for i in range(0, len(cleaned_texts), batch_size):
            batches.append(cleaned_texts[i:i + batch_size])
            
        total_batches = len(batches)
        if total_batches > 1:
            print(f"Обробка {total_batches} батчів паралельно...")
            
        # Обмежуємо конкурентність за допомогою семафора
        sem = asyncio.Semaphore(settings.embedding_concurrency_limit)
        
        async def process_with_sem(batch, idx):
            async with sem:
                return await self._process_batch(batch, idx + 1)
        
        # Запускаємо всі батчі паралельно (з обмеженням)
        tasks = [process_with_sem(batch, i) for i, batch in enumerate(batches)]
        results = await asyncio.gather(*tasks)
        
        # Об'єднуємо результати
        all_embeddings = []
        for batch_result in results:
            all_embeddings.extend(batch_result)
            
        return all_embeddings


class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    """Провайдер embeddings через Sentence Transformers (локальний)"""
    
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.model_name = model_name
        except ImportError:
            raise ImportError(
                "Бібліотека sentence-transformers не встановлена."
            )
    
    def get_embedding_dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()
    
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Генерує embeddings локально (синхронно, але обгорнуто в async)
        """
        try:
            # SentenceTransformers працює синхронно, тому запускаємо в thread pool
            # щоб не блокувати event loop
            loop = asyncio.get_running_loop()
            
            def _run_sync():
                embeddings = self.model.encode(
                    texts,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                return embeddings.tolist()
            
            return await loop.run_in_executor(None, _run_sync)
            
        except Exception as e:
            raise ValueError(f"Помилка генерації embeddings через Sentence Transformers: {str(e)}")


class EmbeddingService:
    """Сервіс для роботи з embeddings"""
    
    def __init__(self, provider: EmbeddingProvider = None, embedding_model: str = None):
        if provider is None:
            provider = self._create_provider_from_config(embedding_model=embedding_model)
        
        self.provider = provider
    
    def _create_provider_from_config(self, embedding_model: str = None) -> EmbeddingProvider:
        model_to_use = embedding_model or settings.openai_embedding_model
        
        if settings.embedding_provider == "openai":
            if not settings.openai_api_key:
                raise ValueError("OpenAI API ключ не налаштований.")
            
            return OpenAIEmbeddingProvider(
                api_key=settings.openai_api_key,
                model=model_to_use
            )
        
        elif settings.embedding_provider == "sentence-transformers":
            return SentenceTransformersEmbeddingProvider(
                model_name=settings.sentence_transformers_model
            )
        
        else:
            raise ValueError(f"Невідомий провайдер embeddings: {settings.embedding_provider}")
    
    def get_embedding_dimension(self) -> int:
        return self.provider.get_embedding_dimension()
    
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Генерує embeddings асинхронно"""
        if not texts:
            return []
        
        if isinstance(self.provider, OpenAIEmbeddingProvider):
            batch_size = settings.embedding_batch_size
            return await self.provider.generate_embeddings(texts, batch_size=batch_size)
        
        return await self.provider.generate_embeddings(texts)
    
    async def generate_embedding(self, text: str) -> List[float]:
        """Генерує embedding для одного тексту"""
        embeddings = await self.generate_embeddings([text])
        return embeddings[0] if embeddings else []


# Кеш сервісів для різних моделей
_embedding_services: dict[str, EmbeddingService] = {}


def get_embedding_service(embedding_model: str = None) -> EmbeddingService:
    global _embedding_services
    model_key = embedding_model or settings.openai_embedding_model
    
    if model_key not in _embedding_services:
        _embedding_services[model_key] = EmbeddingService(embedding_model=embedding_model)
    
    return _embedding_services[model_key]

