"""
Сервіс для роботи з LLM моделями
"""
from abc import ABC, abstractmethod
from typing import List, AsyncGenerator, Union
from app.config import settings


class LLMProvider(ABC):
    """Абстрактний клас для LLM провайдерів"""
    
    @abstractmethod
    async def generate(self, prompt: str, stream: bool = False) -> Union[str, AsyncGenerator[str, None]]:
        """
        Генерує відповідь на основі промпту (асинхронно)
        
        Args:
            prompt: Промпт для LLM
            stream: Чи використовувати streaming
            
        Returns:
            Згенерована відповідь або async generator для streaming
        """
        pass


class OpenAILLMProvider(LLMProvider):
    """Провайдер LLM від OpenAI з підтримкою різних версій GPT"""
    
    def __init__(self, api_key: str, model: str = "gpt-4o", temperature: float = 0.6, max_tokens: int = 1000):
        """
        Ініціалізація OpenAI LLM провайдера
        
        Args:
            api_key: API ключ OpenAI
            model: Назва моделі (gpt-3.5-turbo, gpt-4, gpt-4o, gpt-5, o1, o3)
            temperature: Температура генерації (0-2)
            max_tokens: Максимальна кількість токенів у відповіді
        """
        try:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(api_key=api_key)
            self.model = model
            self.temperature = temperature
            self.max_tokens = max_tokens
        except ImportError:
            raise ImportError(
                "Бібліотека openai не встановлена. Встановіть: pip install openai"
            )
    
    async def generate(self, prompt: str, stream: bool = False) -> Union[str, AsyncGenerator[str, None]]:
        """
        Генерує відповідь через OpenAI API (асинхронно)
        
        Автоматично визначає версію моделі та використовує правильні параметри:
        - GPT-4 та старіші: max_tokens
        - GPT-5+, o1, o3: max_completion_tokens (автоматично збільшує до 4000+)
        """
        try:
            # Визначаємо чи це новіша модель, яка потребує max_completion_tokens
            uses_max_completion_tokens = (
                self.model.startswith("gpt-5") or 
                self.model.startswith("o1") or 
                self.model.startswith("o3")
            )
            
            # GPT-5 та reasoning моделі витрачають токени на внутрішнє "мислення"
            # Потрібно мінімум 4000 токенів, щоб залишилося місце для відповіді
            effective_max_tokens = self.max_tokens
            if uses_max_completion_tokens and self.max_tokens < 4000:
                effective_max_tokens = 4000
                print(f"⚠️  GPT-5 reasoning model: auto-increased tokens {self.max_tokens} → {effective_max_tokens}")
            
            # Базові параметри
            params = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Ви - експерт з реєстрації торговельних марок в Україні. Надавайте точні, професійні консультації з питань інтелектуальної власності."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": self.temperature,
                "stream": stream
            }
            
            # Додаємо параметр обмеження токенів залежно від версії моделі
            if uses_max_completion_tokens:
                params["max_completion_tokens"] = effective_max_tokens
            else:
                params["max_tokens"] = effective_max_tokens
            
            response = await self.client.chat.completions.create(**params)
            
            if stream:
                async def stream_generator():
                    async for chunk in response:
                        if chunk.choices[0].delta.content:
                            yield chunk.choices[0].delta.content
                return stream_generator()
            else:
                return response.choices[0].message.content
                
        except Exception as e:
            raise ValueError(f"Помилка генерації відповіді через OpenAI: {str(e)}")


class LLMService:
    """Сервіс для роботи з LLM"""
    
    def __init__(self, provider: LLMProvider = None, llm_model: str = None):
        """
        Ініціалізація сервісу
        
        Args:
            provider: LLM провайдер (якщо None, використовується з конфігу)
            llm_model: Конкретна LLM модель (перевизначає конфіг)
        """
        if provider is None:
            provider = self._create_provider_from_config(llm_model=llm_model)
        
        self.provider = provider
    
    def _create_provider_from_config(self, llm_model: str = None) -> LLMProvider:
        """
        Створює провайдера на основі конфігурації
        """
        model_to_use = llm_model or settings.llm_model
        
        if settings.llm_provider == "openai":
            if not settings.openai_api_key or settings.openai_api_key == "your_openai_api_key_here":
                raise ValueError(
                    "OpenAI API ключ не налаштований. "
                    "Встановіть OPENAI_API_KEY в .env файлі"
                )
            
            return OpenAILLMProvider(
                api_key=settings.openai_api_key,
                model=model_to_use,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens
            )
        
        else:
            raise ValueError(
                f"Невідомий LLM провайдер: {settings.llm_provider}. "
                f"Наразі підтримується тільки 'openai'"
            )
    
    async def generate(self, prompt: str, stream: bool = False) -> Union[str, AsyncGenerator[str, None]]:
        """
        Генерує відповідь на основі промпту (асинхронно)
        """
        return await self.provider.generate(prompt, stream=stream)
    
    def create_rag_prompt(self, query: str, context_chunks: List[str], sources: List[str] = None, source_details: List[dict] = None) -> str:
        """
        Створює промпт для RAG системи
        
        Args:
            query: Запит користувача
            context_chunks: Релевантні фрагменти з документів
            source_details: Детальна інформація про джерела з номерами (number, filename, позиція)
            
        Returns:
            Сформований промпт
        """
        # Об'єднуємо контекст з пронумерованими джерелами
        if source_details:
            context_parts = []
            for chunk, detail in zip(context_chunks, source_details):
                source_num = detail.get('number', 1)
                
                # Простий заголовок з номером джерела
                header = f"[Джерело {source_num}]"
                context_parts.append(f"{header}\n{chunk}")
            
            context = "\n\n---\n\n".join(context_parts)
        else:
            # Fallback на простий формат
            context = "\n\n".join([
                f"[Джерело {i+1}]\n{chunk}"
                for i, chunk in enumerate(context_chunks)
            ])
        
        # Формуємо промпт
        prompt = f"""Використовуйте наступну інформацію для відповіді на запитання:

{context}

ЗАПИТАННЯ: {query}

КРИТИЧНО ВАЖЛИВІ ІНСТРУКЦІЇ:
1. Відповідайте ВИКЛЮЧНО на основі інформації вище - НЕ додавайте власних знань чи припущень
2. Коли посилаєтесь на інформацію, ОБОВ'ЯЗКОВО вказуйте джерело у форматі [Джерело 1], [Джерело 2] тощо
3. Якщо інформації недостатньо для повної відповіді, чітко вкажіть що саме відсутнє
4. Відповідайте як професійний консультант - БЕЗ згадок про "контекст", "документи" чи "фрагменти"
5. Структуруйте відповідь логічно: використовуйте нумеровані списки, підпункти, заголовки
6. Використовуйте професійну юридичну термінологію
7. Відповідайте українською мовою
8. Для кожного факту або твердження вказуйте номер джерела

ПРИКЛАД посилання на джерела:
"Згідно з нормативними документами [Джерело 1], торговельна марка повинна відповідати певним вимогам. Процедура реєстрації описана детально [Джерело 2]."

ВІДПОВІДЬ:"""
        
        return prompt


# Кеш сервісів для різних моделей
_llm_services: dict[str, LLMService] = {}


def get_llm_service(llm_model: str = None) -> LLMService:
    """
    Отримує LLMService для конкретної моделі
    
    Args:
        llm_model: Назва LLM моделі (якщо None, використовується з конфігу)
    
    Returns:
        LLMService для обраної моделі
    """
    global _llm_services
    
    model_key = llm_model or settings.llm_model
    
    if model_key not in _llm_services:
        _llm_services[model_key] = LLMService(llm_model=llm_model)
    
    return _llm_services[model_key]
