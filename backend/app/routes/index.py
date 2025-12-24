"""
Document indexing endpoints
"""
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Any
import time

from app.handlers.index_handler import (
    process_file_for_indexing,
    store_chunks_in_vector_db
)
from app.config import settings

router = APIRouter()


class ChunkingStats(BaseModel):
    """Статистика для одного файлу"""
    filename: str
    file_size_bytes: int
    detail_chunks: int | None = None
    summary_chunks: int | None = None
    total_chunks: int
    processing_time_ms: int


class IndexResponse(BaseModel):
    message: str
    documents_processed: int
    chunks_created: int
    chunks_stored: int
    chunks_per_document: dict[str, int] = {}
    
    # Детальна статистика
    config: dict[str, Any]
    files_stats: list[ChunkingStats]
    total_time_ms: int


@router.post("/index", response_model=IndexResponse)
async def index_documents(
    files: List[UploadFile] = File(...),
    embedding_model: str = Query(
        default=None,
        description="Модель embeddings (text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002). Якщо не вказано, використовується з конфігу"
    ),
    chunk_size: int = Query(default=None, ge=100, le=5000, description="Розмір чанку в символах (за замовчуванням 256)"),
    chunk_overlap: int = Query(default=None, ge=0, le=500, description="Перекриття чанків в символах (за замовчуванням 64)"),
    chunk_type: str = Query(default="detail", description="Тип чанків: 'detail' (256), 'summary' (1000), або 'both' (обидва)")
):
    """
    Index documents endpoint (admin)
    Accepts multiple files (PDF, DOCX, TXT) and indexes them into vector database
    
    Крок 1: Парсинг файлів
    Крок 2: Розбиття на семантичні чанки
    Крок 3: Генерація embeddings
    Крок 4: Збереження в векторну БД
    
    Документи зберігаються в колекцію: trademark_documents/{embedding_model}
    """
    from app.config import settings
    
    # Використовуємо модель з параметра або з конфігу
    model_to_use = embedding_model or settings.openai_embedding_model
    
    # Використовуємо оптимальні значення за замовчуванням
    chunk_size_to_use = chunk_size if chunk_size is not None else settings.chunk_size_default
    chunk_overlap_to_use = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap_default
    
    if not files:
        raise HTTPException(status_code=400, detail="Не надано файлів")
    
    # Визначаємо які типи чанків створювати
    create_detail = chunk_type in ["detail", "both"]
    create_summary = chunk_type in ["summary", "both"]
    
    # Формуємо повідомлення про створені колекції
    collections_info = []
    if create_detail:
        collections_info.append("detail")
    if create_summary:
        collections_info.append("summary")
    collections_str = " та ".join(collections_info)
    
    print(f"\nНалаштування індексації:")
    print(f"  Embedding модель: {model_to_use}")
    print(f"  Типи чанків: {collections_str}")
    print(f"  Розмір detail чанку: {chunk_size_to_use}")
    print(f"  Overlap detail: {chunk_overlap_to_use}")
    if create_summary:
        print(f"  Розмір summary чанку: 1000")
        print(f"  Overlap summary: 200")
    
    start_time = time.time()
    
    total_chunks = 0
    total_stored = 0
    chunks_per_document = {}
    files_stats = []
    
    # Обробляємо кожен файл
    for file in files:
        try:
            print(f"\nОбробка файлу: {file.filename}")
            file_start = time.time()
            file_chunks_count = 0
            file_stored_count = 0
            detail_chunks_count = 0
            summary_chunks_count = 0
            
            # Читаємо файл один раз на початку
            file_content = await file.read()
            
            if not file_content:
                raise HTTPException(
                    status_code=400,
                    detail=f"Файл {file.filename} порожній"
                )
            
            file_size = len(file_content)
            print(f"  Розмір файлу: {file_size} байт")
            print(f"  Створюємо чанки: {collections_str}")
            
            # Detail chunks
            if create_detail:
                chunks_detail, embeddings_detail = await process_file_for_indexing(
                    file=file,
                    file_content=file_content,
                    chunk_size=chunk_size_to_use,
                    chunk_overlap=chunk_overlap_to_use,
                    embedding_model=model_to_use
                )
                
                # Зберігаємо в detail колекцію
                stored_detail = await store_chunks_in_vector_db(
                    chunks_detail, 
                    embeddings_detail, 
                    embedding_model=model_to_use,
                    collection_suffix="detail"
                )
                detail_chunks_count = len(chunks_detail)
                file_chunks_count += detail_chunks_count
                file_stored_count += stored_detail
                
                print(f"  Detail: створено {detail_chunks_count} чанків, збережено {stored_detail}")
            
            # Summary chunks (для hierarchical search)
            if create_summary:
                chunks_summary, embeddings_summary = await process_file_for_indexing(
                    file=file,
                    file_content=file_content,  # Використовуємо той самий контент
                    chunk_size=1000,  # Великі чанки для summary
                    chunk_overlap=200,
                    embedding_model=model_to_use
                )
                
                # Зберігаємо в summary колекцію
                stored_summary = await store_chunks_in_vector_db(
                    chunks_summary, 
                    embeddings_summary, 
                    embedding_model=model_to_use,
                    collection_suffix="summary"
                )
                summary_chunks_count = len(chunks_summary)
                file_chunks_count += summary_chunks_count
                file_stored_count += stored_summary
                
                print(f"  Summary: створено {summary_chunks_count} чанків, збережено {stored_summary}")
            
            total_chunks += file_chunks_count
            total_stored += file_stored_count
            chunks_per_document[file.filename] = file_chunks_count
            
            file_time = (time.time() - file_start) * 1000
            print(f"  Файл {file.filename} оброблено: {file_chunks_count} чанків створено, {file_stored_count} збережено за {int(file_time)}ms")
            
            # Зберігаємо статистику файлу
            files_stats.append(ChunkingStats(
                filename=file.filename,
                file_size_bytes=file_size,
                detail_chunks=detail_chunks_count if create_detail else None,
                summary_chunks=summary_chunks_count if create_summary else None,
                total_chunks=file_chunks_count,
                processing_time_ms=int(file_time)
            ))
            
        except HTTPException:
            # Перекидаємо HTTP помилки далі
            raise
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Помилка обробки файлу {file.filename}: {str(e)}"
            )
    
    total_time = (time.time() - start_time) * 1000
    
    print(f"\nІНДЕКСАЦІЯ ЗАВЕРШЕНА за {int(total_time)}ms")
    print(f"  Оброблено файлів: {len(files)}")
    print(f"  Створено чанків: {total_chunks}")
    print(f"  Збережено: {total_stored}")
    
    # Формуємо конфіг
    config = {
        'embedding_model': model_to_use,
        'chunk_types': collections_str,
        'detail_chunk_size': chunk_size_to_use if create_detail else None,
        'detail_chunk_overlap': chunk_overlap_to_use if create_detail else None,
        'summary_chunk_size': 1000 if create_summary else None,
        'summary_chunk_overlap': 200 if create_summary else None,
        'collections_created': []
    }
    
    # Додаємо назви створених колекцій
    from app.services.vector_db import get_qdrant_service
    qdrant_service = get_qdrant_service()
    base_collection = qdrant_service.get_collection_name_for_model(model_to_use)
    
    if create_detail:
        config['collections_created'].append(f"{base_collection}_detail")
    if create_summary:
        config['collections_created'].append(f"{base_collection}_summary")
    
    return IndexResponse(
        message=(
            f"Успішно оброблено {len(files)} файл(ів) моделлю {model_to_use}. "
            f"Створено {total_chunks} чанків ({collections_str}). "
            f"Збережено {total_stored} чанків."
        ),
        documents_processed=len(files),
        chunks_created=total_chunks,
        chunks_stored=total_stored,
        chunks_per_document=chunks_per_document,
        config=config,
        files_stats=files_stats,
        total_time_ms=int(total_time)
    )

