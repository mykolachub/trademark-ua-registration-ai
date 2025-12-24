"""
HTTP handlers для індексації документів
"""
from fastapi import UploadFile, HTTPException
from typing import List, Tuple

from app.utils.file_parser import parse_file
from app.services.chunking import chunk_text_semantic, Chunk
from app.services.embeddings import get_embedding_service
from app.services.vector_db import get_qdrant_service


async def process_file_for_indexing(
    file: UploadFile,
    file_content: bytes = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embedding_model: str = None
) -> Tuple[List[Chunk], List[List[float]]]:
    """
    Обробляє файл для індексації: парсить, розбиває на чанки та генерує embeddings
    
    Args:
        file: UploadFile об'єкт від FastAPI
        file_content: Вміст файлу (якщо None, буде прочитано з file)
        chunk_size: Розмір чанку
        chunk_overlap: Перекриття чанків
        embedding_model: Модель embeddings для обробки (якщо None, використовується з конфігу)
        
    Returns:
        Кортеж (список чанків, список embeddings)
        
    Raises:
        HTTPException: Якщо сталася помилка при обробці файлу
    """
    try:
        # Читаємо вміст файлу якщо не передано
        if file_content is None:
            file_content = await file.read()
        
        if not file_content:
            raise HTTPException(
                status_code=400,
                detail=f"Файл {file.filename} порожній"
            )
        
        # Парсимо файл в текст
        text = await parse_file(file_content, file.filename)
        
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail=f"Не вдалося витягти текст з файлу {file.filename}"
            )
        
        # Створюємо метадані для чанків
        metadata = {
            'filename': file.filename,
            'file_type': file.content_type or 'unknown',
            'file_size': len(file_content)
        }
        
        # Розбиваємо на семантичні чанки
        chunks = chunk_text_semantic(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            metadata=metadata
        )
        
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"Не вдалося створити чанки з файлу {file.filename}"
            )
        
        # Генеруємо embeddings для чанків обраною моделлю
        embedding_service = get_embedding_service(embedding_model=embedding_model)
        chunk_texts = [chunk.content for chunk in chunks]
        
        try:
            # Await async generation
            embeddings = await embedding_service.generate_embeddings(chunk_texts)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Помилка генерації embeddings для файлу {file.filename}: {str(e)}"
            )
        
        # Перевіряємо, що кількість embeddings співпадає з кількістю чанків
        if len(embeddings) != len(chunks):
            print(f"Попередження: Кількість embeddings ({len(embeddings)}) не співпадає з кількістю чанків ({len(chunks)})")
            print("Фільтруємо чанки відповідно до embeddings...")
            
            valid_chunks = []
            valid_embeddings = []
            
            for chunk, embedding in zip(chunks, embeddings):
                if chunk.content.strip():
                    valid_chunks.append(chunk)
                    valid_embeddings.append(embedding)
            
            chunks = valid_chunks
            embeddings = valid_embeddings
        
        if len(chunks) != len(embeddings):
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Невідповідність кількості чанків та embeddings після фільтрації: "
                    f"чанків: {len(chunks)}, embeddings: {len(embeddings)}"
                )
            )
        
        return chunks, embeddings
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Помилка обробки файлу {file.filename}: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Внутрішня помилка при обробці файлу {file.filename}: {str(e)}"
        )


async def store_chunks_in_vector_db(
    chunks: List[Chunk],
    embeddings: List[List[float]],
    embedding_model: str = None,
    collection_suffix: str = "detail"
) -> int:
    """
    Зберігає чанки з embeddings в векторну БД
    
    Args:
        chunks: Список чанків
        embeddings: Список embeddings
        embedding_model: Модель embeddings (для визначення колекції)
        collection_suffix: Суфікс для колекції ('detail' або 'summary')
        
    Returns:
        Кількість збережених чанків
        
    Raises:
        HTTPException: Якщо сталася помилка при збереженні
    """
    try:
        from app.config import settings
        
        qdrant_service = get_qdrant_service()
        embedding_service = get_embedding_service(embedding_model=embedding_model)
        
        # Визначаємо модель для назви колекції
        model_to_use = embedding_model or settings.openai_embedding_model
        
        # Генеруємо назву колекції з суфіксом типу
        base_collection = qdrant_service.get_collection_name_for_model(model_to_use)
        collection_name = f"{base_collection}_{collection_suffix}"
        
        # Перевіряємо/створюємо колекцію (await async method)
        vector_size = embedding_service.get_embedding_dimension()
        await qdrant_service.ensure_collection_exists(vector_size, collection_name=collection_name)
        
        # Зберігаємо чанки в відповідну колекцію (await async method)
        point_ids = await qdrant_service.store_chunks(chunks, embeddings, collection_name=collection_name)
        
        return len(point_ids)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Помилка збереження в векторну БД: {str(e)}"
        )

