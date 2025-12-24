"""
Chat endpoints for RAG queries with maximum accuracy
"""
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List

router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


class ProcessingStats(BaseModel):
    """Статистика обробки запиту"""
    # Конфігурація
    config: Dict[str, Any]
    
    # Розширення запиту (замість complexity/decomposition)
    query_expansion: Dict[str, Any] | None = None
    
    # Пошук
    search: Dict[str, Any]
    
    # Reranking
    reranking: Dict[str, Any] | None = None
    
    # Контекст
    context: Dict[str, Any]
    
    # LLM генерація
    generation: Dict[str, Any]
    
    # Загальна статистика
    total_time_ms: int | None = None


class SourceInfo(BaseModel):
    """Інформація про джерело"""
    number: int  # Номер джерела (1, 2, 3...)
    filename: str  # Назва файлу
    start_index: int  # Початок фрагменту
    end_index: int  # Кінець фрагменту
    score: float  # Релевантність (0-1)
    content: str  # Повний текст фрагменту


class ChatResponse(BaseModel):
    response: str
    conversation_id: str | None = None
    sources: list[SourceInfo] | None = None
    embedding_model: str | None = None
    llm_model: str | None = None
    stats: ProcessingStats | None = None


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    embedding_model: str = Query(
        default=None,
        description="Модель embeddings для пошуку (text-embedding-3-small, text-embedding-3-large, text-embedding-ada-002). Якщо не вказано, використовується з конфігу"
    ),
    llm_model: str = Query(
        default=None,
        description="LLM модель для генерації відповіді (gpt-4o, gpt-4-turbo, gpt-5.1, o1, o3). Якщо не вказано, використовується з конфігу"
    ),
    retrieval_limit: int = Query(
        default=None,
        ge=1,
        le=50,
        description="Кількість документів для retrieval (за замовчуванням 15)"
    ),
    enable_reranking: bool = Query(
        default=None,
        description="Увімкнути reranking для покращення точності (за замовчуванням False, для увімкнення передайте True)"
    )
):
    """    
    1. Expand query (generate synonyms/sub-questions)
    2. Generate embeddings for all queries
    3. Search vector database (retrieval_limit candidates)
    4. Rerank results using cross-encoder (if enabled)
    5. Form context from top results
    6. Generate response using LLM
    """
    from app.config import settings
    from app.services.embeddings import get_embedding_service
    from app.services.vector_db import get_qdrant_service
    from app.services.reranking import get_reranking_service
    from app.services.llm import get_llm_service
    
    # Валідація запиту
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Повідомлення не може бути порожнім")
    
    try:
        import time
        start_time = time.time()
        
        from app.services.query_analysis import (
            expand_query,
            deduplicate_results,
            merge_results_with_scores
        )
        
        # Використовуємо параметри або значення з конфігу
        embedding_model_to_use = embedding_model or settings.openai_embedding_model
        llm_model_to_use = llm_model or settings.llm_model
        limit = retrieval_limit or settings.retrieval_limit
        use_reranking = enable_reranking if enable_reranking is not None else settings.reranking_enabled
        
        # Статистика для відповіді
        stats_data = {
            'config': {},
            'query_expansion': None,
            'search': {},
            'reranking': None,
            'context': {},
            'generation': {}
        }
        
        print("\n" + "="*80)
        print(f"🔍 RAG ЗАПИТ (Optimized)")
        print("="*80)
        print(f"Запит користувача: {request.message[:100]}{'...' if len(request.message) > 100 else ''}")
        print(f"Conversation ID: {request.conversation_id or 'новий'}")
        print(f"Embedding модель: {embedding_model_to_use}")
        print(f"LLM модель: {llm_model_to_use}")
        print(f"Retrieval limit: {limit}")
        print(f"Reranking: {'✓ увімкнено' if use_reranking else '✗ вимкнено'}")
        print("="*80)
        
        # Зберігаємо конфігурацію
        stats_data['config'] = {
            'embedding_model': embedding_model_to_use,
            'llm_model': llm_model_to_use,
            'retrieval_limit': limit,
            'score_threshold': settings.retrieval_score_threshold,
            'reranking_enabled': use_reranking,
            'reranking_top_k': settings.reranking_top_k,
            'query_expansion_model': settings.query_expansion_model,
            'hierarchical_search_enabled': settings.enable_hierarchical_search,
            'chunk_size': settings.chunk_size_default,
            'chunk_overlap': settings.chunk_overlap_default
        }
        
        # Крок 1: Query Expansion (завжди виконується)
        print(f"\nКРОК 1: Query Expansion")
        
        exp_start = time.time()
        queries_to_search = await expand_query(
            request.message,
            num_queries=settings.decomposition_num_queries
        )
        exp_time = (time.time() - exp_start) * 1000
        
        print(f"✓ Згенеровано {len(queries_to_search)} запитів:")
        for i, q in enumerate(queries_to_search, 1):
            print(f"  {i}. {q[:80]}{'...' if len(q) > 80 else ''}")
        
        stats_data['query_expansion'] = {
            'original_query': request.message,
            'expanded_queries': queries_to_search,
            'count': len(queries_to_search),
            'time_ms': int(exp_time),
            'model': settings.query_expansion_model
        }
        
        # Крок 2: Генерація embeddings та пошук
        embedding_service = get_embedding_service(embedding_model=embedding_model_to_use)
        qdrant_service = get_qdrant_service()
        base_collection = qdrant_service.get_collection_name_for_model(embedding_model_to_use)
        
        print(f"\nКРОК 2: Генерація embeddings та пошук")
        print(f"Кількість запитів: {len(queries_to_search)}")
        print(f"Базова колекція: {base_collection}")
        
        all_results = []
        
        # Генеруємо embeddings для всіх запитів (асинхронно)
        query_embeddings = await embedding_service.generate_embeddings(queries_to_search)
        
        for idx, (query, query_embedding) in enumerate(zip(queries_to_search, query_embeddings), 1):
            if len(queries_to_search) > 1:
                print(f"\n  Запит {idx}/{len(queries_to_search)}: {query[:60]}...")
            
            # Hierarchical search (якщо увімкнено)
            if settings.enable_hierarchical_search:
                print(f"  Hierarchical search")
                
                # Крок 2.1: Шукаємо в summary колекції
                summary_collection = f"{base_collection}_summary"
                try:
                    summary_results = await qdrant_service.search_similar(
                        query_embedding=query_embedding,
                        collection_name=summary_collection,
                        limit=settings.hierarchical_summary_limit,
                        score_threshold=settings.retrieval_score_threshold
                    )
                    print(f"    Summary: знайдено {len(summary_results)} чанків")
                    all_results.extend(summary_results)
                except Exception as e:
                    print(f"    Summary колекція не знайдена: {str(e)[:50]}")
                
                # Крок 2.2: Шукаємо в detail колекції
                detail_collection = f"{base_collection}_detail"
                try:
                    detail_results = await qdrant_service.search_similar(
                        query_embedding=query_embedding,
                        collection_name=detail_collection,
                        limit=settings.hierarchical_detail_limit,
                        score_threshold=settings.retrieval_score_threshold
                    )
                    print(f"    Detail: знайдено {len(detail_results)} чанків")
                    all_results.extend(detail_results)
                except Exception as e:
                    print(f"    Detail колекція не знайдена: {str(e)[:50]}")
            else:
                # Звичайний пошук в detail колекції
                detail_collection = f"{base_collection}_detail"
                try:
                    results = await qdrant_service.search_similar(
                        query_embedding=query_embedding,
                        collection_name=detail_collection,
                        limit=limit,
                        score_threshold=settings.retrieval_score_threshold
                    )
                    print(f"  ✓ Знайдено {len(results)} чанків")
                    all_results.extend(results)
                except Exception as e:
                    # Fallback: пошук в основній колекції (без суфіксу)
                    print(f"  ⚠️ Detail колекція не знайдена, пробуємо базову...")
                    results = await qdrant_service.search_similar(
                        query_embedding=query_embedding,
                        collection_name=base_collection,
                        limit=limit,
                        score_threshold=settings.retrieval_score_threshold
                    )
                    print(f"  ✓ Знайдено {len(results)} чанків (базова колекція)")
                    all_results.extend(results)
        
        # Об'єднуємо та видаляємо дублікати
        search_time = (time.time() - start_time) * 1000
        
        if len(all_results) == 0:
            print("\nРезультатів не знайдено")
            print("="*80 + "\n")
            
            stats_data['search'] = {
                'queries_count': len(queries_to_search),
                'total_results_found': 0,
                'unique_results': 0,
                'collections_searched': [],
                'time_ms': int(search_time)
            }
            
            return ChatResponse(
                response="Вибачте, я не знайшов релевантної інформації в базі знань для відповіді на ваше запитання. Спробуйте переформулювати запитання або переконайтеся, що документи були проіндексовані.",
                conversation_id=request.conversation_id,
                sources=[],  # Empty list of SourceInfo
                embedding_model=embedding_model_to_use,
                llm_model=llm_model_to_use,
                stats=ProcessingStats(**stats_data)
            )
        
        print(f"\nОб'єднання результатів")
        print(f"Всього знайдено: {len(all_results)} чанків")
        
        # Об'єднуємо результати з однаковим ID (підсумовуючи scores)
        search_results = merge_results_with_scores(all_results)
        print(f"Після об'єднання: {len(search_results)} унікальних чанків")
        
        # Зберігаємо статистику пошуку
        collections_searched = []
        if settings.enable_hierarchical_search:
            collections_searched = [f"{base_collection}_summary", f"{base_collection}_detail"]
        else:
            collections_searched = [f"{base_collection}_detail"]
        
        stats_data['search'] = {
            'queries_count': len(queries_to_search),
            'queries': queries_to_search,
            'total_results_found': len(all_results),
            'unique_results_after_merge': len(search_results),
            'collections_searched': collections_searched,
            'hierarchical_search_used': settings.enable_hierarchical_search,
            'time_ms': int(search_time)
        }
        
        print(f"\nТоп-{min(5, len(search_results))} результатів:")
        for idx, result in enumerate(search_results[:5], 1):
            score = result.get('score', 0)
            match_count = result.get('match_count', 1)
            filename = result.get('filename', 'Unknown')
            content_preview = result.get('content', '')[:60].replace('\n', ' ')
            match_info = f" (знайдено {match_count}x)" if match_count > 1 else ""
            print(f"  {idx}. [{score:.4f}]{match_info} {filename}")
            print(f"     {content_preview}...")
        
        # Крок 3: Reranking
        # Якщо результатів багато - використовуємо reranking
        should_rerank = use_reranking or len(search_results) > 5
        results_before_rerank = len(search_results)
        
        if should_rerank and len(search_results) > 1:
            # Визначаємо кількість результатів
            rerank_top_k = settings.reranking_top_k
            if len(search_results) > 10:
                rerank_top_k = min(15, len(search_results))  # Більше для великої кількості результатів
            
            print(f"\n🎯 КРОК 3: Reranking")
            print(f"Кандидатів: {len(search_results)} → топ-{rerank_top_k}")
            
            rerank_start = time.time()
            reranking_service = get_reranking_service()
            search_results = await reranking_service.rerank(
                query=request.message,
                documents=search_results,
                top_k=rerank_top_k
            )
            rerank_time = (time.time() - rerank_start) * 1000
            
            print(f"✓ Після reranking: {len(search_results)} результатів")
            print(f"\nТоп-{min(5, len(search_results))} після reranking:")
            for idx, result in enumerate(search_results[:5], 1):
                rerank_score = result.get('rerank_score', 0)
                original_score = result.get('original_score', 0)
                filename = result.get('filename', 'Unknown')
                print(f"  {idx}. [{rerank_score:.4f}] (було: {original_score:.4f}) {filename}")
            
            stats_data['reranking'] = {
                'used': True,
                'results_before': results_before_rerank,
                'results_after': len(search_results),
                'top_k': rerank_top_k,
                'reason': 'Auto-enabled for many results' if len(search_results) > 5 else 'Enabled in request',
                'time_ms': int(rerank_time)
            }
        else:
            reason = 'Not needed'
            if not use_reranking and len(search_results) <= 5:
                reason = 'Disabled for simple queries (<= 5 results)'
            elif len(search_results) <= 1:
                reason = 'Not enough results'
            
            print(f"\n⏭️  КРОК 3: Reranking пропущено")
            print(f"   Причина: {reason}")
            
            stats_data['reranking'] = {
                'used': False,
                'reason': reason,
                'results_count': len(search_results)
            }
        
        # Крок 4: Формування контексту
        print(f"\nКРОК 4:Формування контексту")
        context_chunks = [doc['content'] for doc in search_results]
        
        # Формуємо нумеровані джерела (від 1)
        source_details_for_prompt = []  # Для LLM prompt з номерами
        sources_for_response = []  # Для API response з повною інформацією
        
        for idx, doc in enumerate(search_results, 1):
            score = doc.get('rerank_score', doc.get('score', 0))
            filename = doc.get('filename', 'Unknown')
            start_index = doc.get('start_index', 0)
            end_index = doc.get('end_index', 0)
            content = doc.get('content', '')
            
            # Інформація для промпту (з номером для LLM)
            source_details_for_prompt.append({
                'number': idx,
                'filename': filename,
                'start_index': start_index,
                'end_index': end_index,
                'score': score
            })
            
            # Structured info для API response (з повним текстом)
            sources_for_response.append(SourceInfo(
                number=idx,
                filename=filename,
                start_index=start_index,
                end_index=end_index,
                score=score,
                content=content
            ))
        
        total_context_length = sum(len(chunk) for chunk in context_chunks)
        unique_files = len(set(doc.get('filename', 'Unknown') for doc in search_results))
        
        print(f"Кількість чанків: {len(context_chunks)}")
        print(f"Загальна довжина контексту: {total_context_length} символів")
        print(f"Унікальних файлів: {unique_files}")
        
        # Зберігаємо статистику контексту
        stats_data['context'] = {
            'chunks_count': len(context_chunks),
            'total_length_chars': total_context_length,
            'avg_chunk_length': int(total_context_length / len(context_chunks)) if context_chunks else 0,
            'unique_files': unique_files,
            'sources': [s.filename for s in sources_for_response]
        }
        
        # Крок 5: Генерація відповіді через LLM
        print(f"\nКРОК 5: Генерація відповіді")
        print(f"LLM модель: {llm_model_to_use}")
        
        llm_service = get_llm_service(llm_model=llm_model_to_use)
        prompt = llm_service.create_rag_prompt(
            query=request.message,
            context_chunks=context_chunks,
            source_details=source_details_for_prompt
        )
        
        prompt_length = len(prompt)
        estimated_tokens = prompt_length // 4
        print(f"Довжина промпту: {prompt_length} символів (~{estimated_tokens} токенів)")
        
        gen_start = time.time()
        response_text = await llm_service.generate(prompt, stream=False)
        gen_time = (time.time() - gen_start) * 1000
        
        response_length = len(response_text)
        response_tokens = response_length // 4
        
        print(f"Відповідь згенерована ({response_length} символів, ~{response_tokens} токенів)")
        
        # Зберігаємо статистику генерації
        stats_data['generation'] = {
            'model': llm_model_to_use,
            'prompt_length_chars': prompt_length,
            'prompt_tokens_estimated': estimated_tokens,
            'response_length_chars': response_length,
            'response_tokens_estimated': response_tokens,
            'time_ms': int(gen_time)
        }
        
        # Загальний час обробки
        total_time = (time.time() - start_time) * 1000
        stats_data['total_time_ms'] = int(total_time)
        
        print("\n" + "="*80)
        print(f"RAG ЗАПИТ УСПІШНО ОБРОБЛЕНО за {int(total_time)}ms")
        print("="*80 + "\n")
        
        return ChatResponse(
            response=response_text,
            conversation_id=request.conversation_id,
            sources=sources_for_response,
            embedding_model=embedding_model_to_use,
            llm_model=llm_model_to_use,
            stats=ProcessingStats(**stats_data)
        )
        
    except HTTPException:
        raise
    except ValueError as e:
        print(f"\nValueError: {str(e)}")
        print("="*80 + "\n")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"\nПОМИЛКА при обробці RAG запиту:")
        print(f"Тип помилки: {type(e).__name__}")
        print(f"Деталі: {str(e)}")
        import traceback
        traceback.print_exc()
        print("="*80 + "\n")
        raise HTTPException(
            status_code=500,
            detail=f"Помилка обробки запиту: {str(e)}"
        )
