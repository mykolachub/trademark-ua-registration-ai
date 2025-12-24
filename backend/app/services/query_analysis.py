"""
Сервіс для аналізу та обробки запитів користувача
"""
import re
from typing import List, Dict, Any
from app.config import settings


async def validate_query(query: str) -> tuple[bool, str]:
    """
    Валідує запит користувача перед обробкою.
    Перевіряє чи запит релевантний темі реєстрації торговельних марок.
    
    Args:
        query: Запит користувача
        
    Returns:
        tuple[bool, str]: (чи валідний запит, причина якщо невалідний)
    """
    from app.services.llm import get_llm_service
    
    # Базова валідація
    if not query or len(query.strip()) < 3:
        return False, "Занадто короткий запит"
    
    # Перевірка на безглуздий текст (випадкові символи)
    # Якщо більше 50% символів не є літерами/цифрами/пробілами
    valid_chars = sum(1 for c in query if c.isalnum() or c.isspace() or c in ".,!?-—()[]{}:;'\"")
    if valid_chars / len(query) < 0.5:
        return False, "Нерозбірливий текст"
    
    # Перевірка на наявність хоча б одного слова (3+ літери)
    words = re.findall(r'\b[а-яіїєґА-ЯІЇЄҐa-zA-Z]{3,}\b', query)
    if len(words) == 0:
        return False, "Відсутні зрозумілі слова"
    
    try:
        # Використовуємо LLM для перевірки релевантності
        llm_service = get_llm_service(llm_model=settings.query_expansion_model)
        
        validation_prompt = f"""Ти - система валідації запитів для бота-консультанта з реєстрації торговельних марок в Україні.

Запит користувача: "{query}"

Визнач чи цей запит:
1. Релевантний темі реєстрації торговельних марок, інтелектуальної власності, патентів, авторських прав
2. Є зрозумілим питанням або проханням про допомогу
3. НЕ є безглуздим набором символів, спамом або провокацією

Відповідай ТІЛЬКИ одним словом:
- "ТАК" - якщо запит валідний і релевантний
- "НІ" - якщо запит нерелевантний, безглуздий або неприйнятний

Відповідь:"""
        
        response = await llm_service.generate(validation_prompt, stream=False)
        response_cleaned = response.strip().upper()
        
        if "НІ" in response_cleaned or "NO" in response_cleaned:
            return False, "Запит не стосується теми реєстрації торговельних марок або є нерелевантним"
        
        return True, ""
        
    except Exception as e:
        print(f"Помилка при валідації запиту: {str(e)}")
        # У разі помилки дозволяємо запит (fail-open)
        return True, ""


async def expand_query(query: str, num_queries: int = 3) -> List[str]:
    """
    Розширює запит користувача, генеруючи синоніми та підпитання для покращення пошуку.
    Використовує швидку LLM модель (gpt-4o-mini).
    
    Args:
        query: Запит користувача
        num_queries: Кількість додаткових запитів
        
    Returns:
        Список запитів (оригінальний + згенеровані)
    """
    from app.services.llm import get_llm_service
    from app.config import settings
    
    try:
        # ВАЛІДАЦІЯ ЗАПИТУ
        is_valid, reason = await validate_query(query)
        if not is_valid:
            print(f"⚠️  Запит не пройшов валідацію: {reason}")
            print(f"   Повертаємо тільки оригінальний запит без розширення")
            return [query]
        
        # Використовуємо спеціальну модель для expansion
        llm_service = get_llm_service(llm_model=settings.query_expansion_model)
        
        prompt = f"""Ти - експерт з права інтелектуальної власності в Україні. Твоє завдання - покращити пошук інформації в базі знань.

Користувач задав питання: "{query}"

Згенеруй {num_queries} пошукових запитів, які допоможуть знайти максимально повну та релевантну інформацію для відповіді.
Якщо питання конкретне (наприклад, "ціна", "строки") - додай синоніми та пов'язані терміни.
Якщо питання загальне (наприклад, "як зареєструвати") - розбий його на ключові етапи або підпитання.

Вимоги:
1. Запити мають бути українською мовою.
2. Запити мають бути конкретними та стосуватися права інтелектуальної власності.
3. Поверни ТІЛЬКИ список запитів, кожен з нового рядка. Без нумерації, без пояснень.

Список запитів:"""
        
        response = await llm_service.generate(prompt, stream=False)
        
        # Парсимо відповідь
        lines = response.strip().split('\n')
        expanded_queries = [query]  # Завжди включаємо оригінальний запит першим
        
        for line in lines:
            # Очищення від нумерації та зайвих символів
            cleaned = re.sub(r'^\s*[\d\-\.\)]+\s*', '', line).strip()
            cleaned = cleaned.strip('"\'')
            
            if cleaned and len(cleaned) > 5 and cleaned.lower() != query.lower():
                expanded_queries.append(cleaned)
        
        # Обмежуємо кількість (оригінал + num_queries)
        return expanded_queries[:num_queries + 1]
        
    except Exception as e:
        print(f"Помилка при Query Expansion: {str(e)}")
        # Fallback: повертаємо тільки оригінальний запит
        return [query]


def deduplicate_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Видаляє дублікати з результатів пошуку на основі ID.
    
    Args:
        results: Список результатів пошуку
        
    Returns:
        Список унікальних результатів
    """
    seen_ids = set()
    unique_results = []
    
    for result in results:
        result_id = result.get('id')
        if result_id and result_id not in seen_ids:
            seen_ids.add(result_id)
            unique_results.append(result)
    
    return unique_results


def merge_results_with_scores(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Об'єднує результати з однаковим ID, підсумовуючи scores.
    Це корисно коли один і той самий чанк знайдений для різних підпитань.
    
    Args:
        results: Список результатів пошуку
        
    Returns:
        Список об'єднаних результатів з агрегованими scores
    """
    merged = {}
    
    for result in results:
        result_id = result.get('id')
        if not result_id:
            continue
            
        if result_id in merged:
            # Підсумовуємо scores (чим більше разів знайдений, тим релевантніший)
            merged[result_id]['score'] += result.get('score', 0)
            merged[result_id]['match_count'] = merged[result_id].get('match_count', 1) + 1
        else:
            result_copy = result.copy()
            result_copy['match_count'] = 1
            merged[result_id] = result_copy
    
    # Сортуємо за агрегованим score
    sorted_results = sorted(merged.values(), key=lambda x: x['score'], reverse=True)
    
    return sorted_results
