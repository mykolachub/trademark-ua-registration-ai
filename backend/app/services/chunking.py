"""
Сервіс для розбиття тексту на семантичні чанки
"""
from typing import List
from dataclasses import dataclass


@dataclass
class Chunk:
    """Клас для представлення чанку тексту"""
    content: str
    start_index: int
    end_index: int
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class SemanticChunker:
    """
    Клас для семантичного чанкінгу тексту
    
    Використовує embeddings для визначення семантичних меж між частинами тексту
    """
    
    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 64,
        similarity_threshold: float = 0.8
    ):
        """
        Ініціалізація SemanticChunker
        
        Args:
            chunk_size: Максимальний розмір чанку в символах (компактний 256)
            chunk_overlap: Перекриття між чанками в символах (64, що становить 25%)
            similarity_threshold: Поріг схожості для визначення семантичних меж (оптимально 0.8)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.similarity_threshold = similarity_threshold
        self._embedding_model = None
    
    def _get_embedding_model(self):
        """
        Ліниве завантаження моделі embeddings
        Використовує sentence-transformers для семантичного аналізу
        """
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                # Використовуємо мультимовну модель для підтримки української
                self._embedding_model = SentenceTransformer(
                    'paraphrase-multilingual-MiniLM-L12-v2'
                )
            except ImportError:
                raise ImportError(
                    "Бібліотека sentence-transformers не встановлена. "
                    "Встановіть: pip install sentence-transformers"
                )
        return self._embedding_model
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Розбиває текст на речення
        
        Args:
            text: Текст для розбиття
            
        Returns:
            Список речень
        """
        import re
        
        # Простий regex для розбиття на речення
        # Підтримує українську та англійську мови
        sentence_endings = r'[.!?]\s+'
        sentences = re.split(sentence_endings, text)
        
        # Фільтруємо порожні речення
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Обчислює семантичну схожість між двома текстами
        
        Args:
            text1: Перший текст
            text2: Другий текст
            
        Returns:
            Коефіцієнт схожості від 0 до 1
        """
        try:
            model = self._get_embedding_model()
            embeddings = model.encode([text1, text2])
            
            # Обчислюємо cosine similarity
            import numpy as np
            
            similarity = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            
            return float(similarity)
        except Exception as e:
            # Якщо не вдалося обчислити схожість, повертаємо нейтральне значення
            print(f"Помилка обчислення схожості: {e}")
            return 0.6
    
    def chunk_text(self, text: str, metadata: dict = None) -> List[Chunk]:
        """
        Розбиває текст на семантичні чанки
        
        Args:
            text: Текст для розбиття
            metadata: Додаткові метадані для чанків
            
        Returns:
            Список чанків
        """
        if not text.strip():
            return []
        
        # Спочатку розбиваємо на речення
        sentences = self._split_into_sentences(text)
        
        if not sentences:
            return [Chunk(content=text, start_index=0, end_index=len(text), metadata=metadata or {})]
        
        chunks = []
        current_chunk_sentences = []
        current_chunk_size = 0
        start_index = 0
        
        for i, sentence in enumerate(sentences):
            sentence_size = len(sentence)
            
            # Якщо додавання речення не перевищить chunk_size
            if current_chunk_size + sentence_size <= self.chunk_size:
                current_chunk_sentences.append(sentence)
                current_chunk_size += sentence_size
            else:
                # Перевіряємо семантичну схожість з попереднім реченням
                if len(current_chunk_sentences) > 0 and i > 0:
                    prev_sentence = sentences[i - 1]
                    similarity = self._calculate_similarity(
                        prev_sentence,
                        sentence
                    )
                    
                    # Якщо схожість висока, продовжуємо поточний чанк
                    if similarity > self.similarity_threshold:
                        current_chunk_sentences.append(sentence)
                        current_chunk_size += sentence_size
                        continue
                
                # Зберігаємо поточний чанк
                chunk_content = " ".join(current_chunk_sentences)
                end_index = start_index + len(chunk_content)
                
                chunk_metadata = (metadata or {}).copy()
                chunk_metadata.update({
                    'sentence_count': len(current_chunk_sentences),
                    'char_count': len(chunk_content)
                })
                
                chunks.append(Chunk(
                    content=chunk_content,
                    start_index=start_index,
                    end_index=end_index,
                    metadata=chunk_metadata
                ))
                
                # Починаємо новий чанк з перекриттям
                overlap_sentences = []
                overlap_size = 0
                
                # Додаємо останні речення для перекриття
                for j in range(len(current_chunk_sentences) - 1, -1, -1):
                    sent = current_chunk_sentences[j]
                    if overlap_size + len(sent) <= self.chunk_overlap:
                        overlap_sentences.insert(0, sent)
                        overlap_size += len(sent)
                    else:
                        break
                
                current_chunk_sentences = overlap_sentences + [sentence]
                current_chunk_size = overlap_size + sentence_size
                start_index = end_index - overlap_size
        
        # Додаємо останній чанк
        if current_chunk_sentences:
            chunk_content = " ".join(current_chunk_sentences)
            end_index = start_index + len(chunk_content)
            
            chunk_metadata = (metadata or {}).copy()
            chunk_metadata.update({
                'sentence_count': len(current_chunk_sentences),
                'char_count': len(chunk_content)
            })
            
            chunks.append(Chunk(
                content=chunk_content,
                start_index=start_index,
                end_index=end_index,
                metadata=chunk_metadata
            ))
        
        return chunks


def chunk_text_semantic(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    similarity_threshold: float = 0.6,
    metadata: dict = None
) -> List[Chunk]:
    """
    Зручна функція для семантичного чанкінгу тексту
    
    Args:
        text: Текст для розбиття
        chunk_size: Максимальний розмір чанку
        chunk_overlap: Перекриття між чанками
        similarity_threshold: Поріг схожості
        metadata: Метадані для чанків
        
    Returns:
        Список чанків
    """
    chunker = SemanticChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        similarity_threshold=similarity_threshold
    )
    return chunker.chunk_text(text, metadata=metadata)

