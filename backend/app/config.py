"""
Конфігурація застосунку
"""
import os
from typing import Literal
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Налаштування застосунку"""
    
    # OpenAI
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    
    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection_name: str = "trademark_documents"
    qdrant_timeout: int = 60  # Таймаут в секундах
    qdrant_batch_size: int = 100  # Розмір батчу для збереження в Qdrant
    
    # Embedding Provider
    embedding_provider: Literal["openai", "sentence-transformers"] = "openai"
    sentence_transformers_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    
    # Batching для embeddings (OpenAI має ліміт 300k токенів на запит)
    embedding_batch_size: int = 100  # Кількість текстів в одному батчі
    embedding_concurrency_limit: int = 5  # Максимальна кількість одночасних запитів
    
    # Оптимальні параметри для chunking (для максимальної точності)
    chunk_size_default: int = 256  # Компактний розмір чанку
    chunk_overlap_default: int = 64  # 25% overlap для збереження контексту
    similarity_threshold: float = 0.8  # Поріг для semantic chunking
    
    # RAG retrieval параметри
    retrieval_limit: int = 15  # Кількість кандидатів для retrieval
    retrieval_score_threshold: float = 0.6  # Мінімальна схожість
    reranking_enabled: bool = False  # Увімкнути reranking (за замовчуванням вимкнено для швидкості)
    reranking_top_k: int = 5  # Кількість результатів після reranking
    
    # Query complexity analysis
    enable_query_decomposition: bool = True  # Автоматичне розбиття складних питань
    decomposition_threshold: int = 3  # Мінімальний score для decomposition
    decomposition_num_queries: int = 3  # Кількість підпитань
    query_expansion_model: str = "gpt-4o-mini"  # Модель для розширення запиту
    
    # Hierarchical retrieval
    enable_hierarchical_search: bool = True  # Пошук в summary та detail чанках
    hierarchical_summary_limit: int = 3  # Кількість summary чанків
    hierarchical_detail_limit: int = 5  # Кількість detail чанків на summary
    
    # LLM
    llm_provider: Literal["openai", "anthropic", "gemini"] = "openai"
    llm_model: str = "gpt-5.1"  # Оновлено до gpt-4o (швидше та дешевше)
    # llm_model: str = "gpt-4o"  # Оновлено до gpt-4o (швидше та дешевше)
    llm_temperature: float = 0.6
    llm_max_tokens: int = 1000
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Глобальний екземпляр конфігурації
settings = Settings()

