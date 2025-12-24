"""
Сервіс для reranking результатів пошуку
"""
from typing import List, Dict, Any, Tuple
from app.config import settings


class RerankingService:
    """Сервіс для покращення точності пошуку через reranking"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Ініціалізація reranking сервісу
        
        Args:
            model_name: Назва cross-encoder моделі
        """
        self.model_name = model_name
        self._model = None
    
    def _get_model(self):
        """Ліниве завантаження моделі cross-encoder"""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                print(f"Завантажено reranking модель: {self.model_name}")
            except ImportError:
                raise ImportError(
                    "Бібліотека sentence-transformers не встановлена. "
                    "Встановіть: pip install sentence-transformers"
                )
        return self._model
    
    async def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Rerank документів на основі релевантності до запиту (асинхронно)
        
        Args:
            query: Запит користувача
            documents: Список документів з полем 'content'
            top_k: Кількість топ результатів (якщо None, використовується з конфігу)
            
        Returns:
            Відсортований список документів з оновленим score
        """
        if not documents:
            return []
        
        if top_k is None:
            top_k = settings.reranking_top_k
        
        import asyncio
        loop = asyncio.get_running_loop()
        
        def _run_sync():
            # Отримуємо модель
            model = self._get_model()
            
            # Готуємо пари (query, document) для cross-encoder
            pairs = [(query, doc.get('content', '')) for doc in documents]
            
            # Обчислюємо scores
            scores = model.predict(pairs)
            
            # Додаємо reranking scores до документів
            reranked_docs = []
            for doc, score in zip(documents, scores):
                doc_copy = doc.copy()
                doc_copy['rerank_score'] = float(score)
                doc_copy['original_score'] = doc.get('score', 0.0)
                reranked_docs.append(doc_copy)
            
            # Сортуємо за rerank_score
            reranked_docs.sort(key=lambda x: x['rerank_score'], reverse=True)
            
            # Повертаємо топ-k результатів
            return reranked_docs[:top_k]
            
        return await loop.run_in_executor(None, _run_sync)


# Глобальний екземпляр сервісу
_reranking_service: RerankingService = None


def get_reranking_service() -> RerankingService:
    """Отримує глобальний екземпляр RerankingService"""
    global _reranking_service
    if _reranking_service is None:
        _reranking_service = RerankingService()
    return _reranking_service

