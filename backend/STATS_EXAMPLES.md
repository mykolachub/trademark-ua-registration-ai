# API Statistics Examples

Цей файл містить приклади детальної статистики, яку повертають API endpoints.

## `/api/index` - Індексація документів

### Приклад запиту:
```bash
curl -X POST "http://localhost:8000/api/index?embedding_model=text-embedding-3-large&chunk_type=both" \
  -F "files=@trademark_law.pdf"
```

### Приклад відповіді з детальною статистикою:
```json
{
  "message": "Успішно оброблено 1 файл(ів) моделлю text-embedding-3-large. Створено 600 чанків (detail та summary). Збережено 600 чанків.",
  "documents_processed": 1,
  "chunks_created": 600,
  "chunks_stored": 600,
  "chunks_per_document": {
    "trademark_law.pdf": 600
  },
  "config": {
    "embedding_model": "text-embedding-3-large",
    "chunk_types": "detail та summary",
    "detail_chunk_size": 256,
    "detail_chunk_overlap": 64,
    "summary_chunk_size": 1000,
    "summary_chunk_overlap": 200,
    "collections_created": [
      "trademark_documents_text_embedding_3_large_detail",
      "trademark_documents_text_embedding_3_large_summary"
    ]
  },
  "files_stats": [
    {
      "filename": "trademark_law.pdf",
      "file_size_bytes": 1234567,
      "detail_chunks": 500,
      "summary_chunks": 100,
      "total_chunks": 600,
      "processing_time_ms": 12500
    }
  ],
  "total_time_ms": 12750
}
```

### Пояснення полів:

#### `config` - Конфігурація індексації
- `embedding_model` - модель для генерації embeddings
- `chunk_types` - типи чанків (detail, summary, або обидва)
- `detail_chunk_size` - розмір detail чанку в символах
- `detail_chunk_overlap` - перекриття detail чанків
- `summary_chunk_size` - розмір summary чанку в символах
- `summary_chunk_overlap` - перекриття summary чанків
- `collections_created` - список створених колекцій в Qdrant

#### `files_stats` - Статистика кожного файлу
- `filename` - назва файлу
- `file_size_bytes` - розмір файлу в байтах
- `detail_chunks` - кількість detail чанків
- `summary_chunks` - кількість summary чанків
- `total_chunks` - загальна кількість чанків
- `processing_time_ms` - час обробки файлу в мілісекундах

#### `total_time_ms` - Загальний час індексації

---

## `/api/chat` - RAG запит (простий, specific)

### Приклад запиту:
```bash
curl -X POST "http://localhost:8000/api/chat?embedding_model=text-embedding-3-large&llm_model=gpt-4" \
  -H "Content-Type: application/json" \
  -d '{"message": "Що таке торговельна марка?"}'
```

### Приклад відповіді (SIMPLE QUERY):
```json
{
  "response": "Торговельна марка — це позначення, за яким товари і послуги одних осіб відрізняються від товарів і послуг інших осіб...",
  "conversation_id": null,
  "sources": [
    "trademark_law.pdf (позиція 1234-1490, релевантність 94.5%): \"Торговельна марка — це позначення, за яким товари і по...\"",
    "trademark_law.pdf (позиція 5678-5934, релевантність 89.2%): \"Об'єктом торговельної марки можуть бути слова, літери...\""
  ],
  "embedding_model": "text-embedding-3-large",
  "llm_model": "gpt-4",
  "stats": {
    "config": {
      "embedding_model": "text-embedding-3-large",
      "llm_model": "gpt-4",
      "retrieval_limit": 15,
      "score_threshold": 0.6,
      "reranking_enabled": false,
      "reranking_top_k": 5,
      "query_decomposition_enabled": true,
      "decomposition_threshold": 3,
      "hierarchical_search_enabled": true,
      "chunk_size": 256,
      "chunk_overlap": 64
    },
    "query_complexity": {
      "type": "specific",
      "score": -2,
      "reasons": [
        "починається з конкретного питального слова",
        "короткий запит з конкретним ключовим словом"
      ],
      "is_broad": false,
      "is_very_broad": false,
      "will_use_decomposition": false,
      "will_use_hierarchical": false
    },
    "decomposition": {
      "used": false,
      "reason": "Query not complex enough (score -2 < threshold 3)"
    },
    "search": {
      "queries_count": 1,
      "queries": null,
      "total_results_found": 5,
      "unique_results_after_merge": 5,
      "collections_searched": [
        "trademark_documents_text_embedding_3_large_detail"
      ],
      "hierarchical_search_used": false,
      "time_ms": 145
    },
    "reranking": {
      "used": false,
      "reason": "Disabled for simple queries",
      "results_count": 5
    },
    "context": {
      "chunks_count": 5,
      "total_length_chars": 1280,
      "avg_chunk_length": 256,
      "unique_files": 1,
      "sources": [
        "trademark_law.pdf",
        "trademark_law.pdf",
        "trademark_law.pdf",
        "trademark_law.pdf",
        "trademark_law.pdf"
      ]
    },
    "generation": {
      "model": "gpt-4",
      "prompt_length_chars": 1856,
      "prompt_tokens_estimated": 464,
      "response_length_chars": 245,
      "response_tokens_estimated": 61,
      "time_ms": 1234
    },
    "total_time_ms": 1450
  }
}
```

---

## `/api/chat` - RAG запит (складний, broad з decomposition)

### Приклад запиту:
```bash
curl -X POST "http://localhost:8000/api/chat?embedding_model=text-embedding-3-large&llm_model=gpt-4&enable_reranking=true" \
  -H "Content-Type: application/json" \
  -d '{"message": "Дай детальну інструкцію як зареєструвати торговельну марку, від подання заявки до отримання свідоцтва"}'
```

### Приклад відповіді (BROAD QUERY з DECOMPOSITION):
```json
{
  "response": "Процес реєстрації торговельної марки складається з наступних етапів:\n\n1. Підготовка та подання заявки...\n2. Формальна експертиза...\n3. Публікація...",
  "conversation_id": null,
  "sources": [
    "trademark_law.pdf (позиція 12340-13340, релевантність 97.8%): \"Заявка на реєстрацію торговельної марки подається...\""
  ],
  "embedding_model": "text-embedding-3-large",
  "llm_model": "gpt-4",
  "stats": {
    "config": {
      "embedding_model": "text-embedding-3-large",
      "llm_model": "gpt-4",
      "retrieval_limit": 15,
      "score_threshold": 0.6,
      "reranking_enabled": true,
      "reranking_top_k": 5,
      "query_decomposition_enabled": true,
      "decomposition_threshold": 3,
      "hierarchical_search_enabled": true,
      "chunk_size": 256,
      "chunk_overlap": 64
    },
    "query_complexity": {
      "type": "broad",
      "score": 5,
      "reasons": [
        "використано 'як' у значенні 'як зробити' (покрокова інструкція)",
        "знайдено broad-ключове слово: 'інструкція'",
        "знайдено broad-ключове слово: 'етап'",
        "довгий/оглядовий запит (ознака broad)"
      ],
      "is_broad": true,
      "is_very_broad": true,
      "will_use_decomposition": true,
      "will_use_hierarchical": true
    },
    "decomposition": {
      "used": true,
      "original_query": "Дай детальну інструкцію як зареєструвати торговельну марку, від подання заявки до отримання свідоцтва",
      "sub_queries": [
        "Як подати заявку на реєстрацію торговельної марки?",
        "Який процес розгляду заявки на торговельну марку?",
        "Як отримати свідоцтво про реєстрацію торговельної марки?"
      ],
      "num_sub_queries": 3,
      "time_ms": 567,
      "reason": "Broad query with score 5 >= threshold 3"
    },
    "search": {
      "queries_count": 3,
      "queries": [
        "Як подати заявку на реєстрацію торговельної марки?",
        "Який процес розгляду заявки на торговельну марку?",
        "Як отримати свідоцтво про реєстрацію торговельної марки?"
      ],
      "total_results_found": 24,
      "unique_results_after_merge": 18,
      "collections_searched": [
        "trademark_documents_text_embedding_3_large_summary",
        "trademark_documents_text_embedding_3_large_detail"
      ],
      "hierarchical_search_used": true,
      "time_ms": 456
    },
    "reranking": {
      "used": true,
      "results_before": 18,
      "results_after": 10,
      "top_k": 10,
      "reason": "Auto-enabled for broad query",
      "time_ms": 892
    },
    "context": {
      "chunks_count": 10,
      "total_length_chars": 3240,
      "avg_chunk_length": 324,
      "unique_files": 1,
      "sources": [
        "trademark_law.pdf"
      ]
    },
    "generation": {
      "model": "gpt-4",
      "prompt_length_chars": 4856,
      "prompt_tokens_estimated": 1214,
      "response_length_chars": 1456,
      "response_tokens_estimated": 364,
      "time_ms": 3456
    },
    "total_time_ms": 5500
  }
}
```

---

## Пояснення полів статистики `/api/chat`

### `config` - Конфігурація RAG системи
Всі параметри, які використовувались для обробки запиту.

### `query_complexity` - Аналіз складності запиту
- `type`: "specific" (конкретний) або "broad" (обширний)
- `score`: числова оцінка складності (позитивна → broad, негативна → specific)
- `reasons`: список ознак, які вплинули на класифікацію
- `is_broad`: чи запит обширний
- `is_very_broad`: чи запит дуже обширний (потребує decomposition)
- `will_use_decomposition`: чи буде використано decomposition
- `will_use_hierarchical`: чи буде використано hierarchical search

### `decomposition` - Query Decomposition
Розбиття складного запиту на підзапити.
- `used`: чи було використано
- `original_query`: оригінальний запит
- `sub_queries`: список підзапитів
- `num_sub_queries`: кількість підзапитів
- `time_ms`: час decomposition
- `reason`: причина використання/невикористання

### `search` - Пошук в векторній БД
- `queries_count`: кількість запитів для пошуку
- `queries`: список запитів (якщо decomposition)
- `total_results_found`: всього знайдено чанків
- `unique_results_after_merge`: унікальних після об'єднання
- `collections_searched`: список колекцій, де здійснювався пошук
- `hierarchical_search_used`: чи використовувався hierarchical search
- `time_ms`: час пошуку

### `reranking` - Reranking результатів
Покращення якості через cross-encoder.
- `used`: чи було використано
- `results_before`: кількість результатів до reranking
- `results_after`: кількість результатів після reranking
- `top_k`: скільки топ результатів взято
- `reason`: причина використання/невикористання
- `time_ms`: час reranking

### `context` - Формування контексту
- `chunks_count`: кількість чанків в контексті
- `total_length_chars`: загальна довжина контексту
- `avg_chunk_length`: середня довжина чанку
- `unique_files`: кількість унікальних файлів
- `sources`: список файлів-джерел

### `generation` - LLM генерація
- `model`: модель LLM
- `prompt_length_chars`: довжина промпту в символах
- `prompt_tokens_estimated`: оцінка токенів промпту
- `response_length_chars`: довжина відповіді в символах
- `response_tokens_estimated`: оцінка токенів відповіді
- `time_ms`: час генерації

### `total_time_ms` - Загальний час обробки запиту

---

## Аналіз продуктивності

### Розподіл часу для Simple Query (~1450ms):
- 🔍 Search: 145ms (10%)
- 🤖 LLM Generation: 1234ms (85%)
- ⚙️ Інше: 71ms (5%)

### Розподіл часу для Broad Query (~5500ms):
- 🔀 Query Decomposition: 567ms (10%)
- 🔍 Search: 456ms (8%)
- 🎯 Reranking: 892ms (16%)
- 🤖 LLM Generation: 3456ms (63%)
- ⚙️ Інше: 129ms (3%)

### Висновки:
1. **LLM Generation** - найповільніша частина (63-85% часу)
2. **Reranking** - суттєво покращує якість, але додає 15-20% часу
3. **Query Decomposition** - незначний overhead (~10%) для складних запитів
4. **Search** - дуже швидкий завдяки Qdrant (8-10%)

### Рекомендації для оптимізації:
- Для простих запитів: вимкнути reranking
- Для складних запитів: використовувати decomposition + reranking
- Для real-time систем: використовувати streaming для LLM generation
- Для batch операцій: збільшити retrieval_limit та reranking_top_k

