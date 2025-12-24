"""
Утиліти для парсингу різних форматів файлів
"""
from typing import Optional
import io


async def parse_text_file(file_content: bytes, filename: str) -> str:
    """
    Парсить текстовий файл
    
    Args:
        file_content: Байти файлу
        filename: Ім'я файлу
        
    Returns:
        Текстовий вміст файлу
    """
    try:
        # Спробуємо декодувати як UTF-8
        text = file_content.decode('utf-8')
        return text
    except UnicodeDecodeError:
        # Якщо не вдалося, спробуємо інші кодування
        try:
            text = file_content.decode('latin-1')
            return text
        except Exception as e:
            raise ValueError(f"Не вдалося декодувати файл {filename}: {str(e)}")


async def parse_pdf_file(file_content: bytes, filename: str) -> str:
    """
    Парсить PDF файл
    
    Args:
        file_content: Байти PDF файлу
        filename: Ім'я файлу
        
    Returns:
        Текстовий вміст PDF
        
    Raises:
        ValueError: Якщо не вдалося розпарсити PDF
    """
    try:
        import pypdf
        
        pdf_file = io.BytesIO(file_content)
        pdf_reader = pypdf.PdfReader(pdf_file)
        
        text_parts = []
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        
        return "\n\n".join(text_parts)
    except ImportError:
        raise ValueError("Бібліотека pypdf не встановлена. Встановіть: pip install pypdf")
    except Exception as e:
        raise ValueError(f"Не вдалося розпарсити PDF файл {filename}: {str(e)}")


async def parse_docx_file(file_content: bytes, filename: str) -> str:
    """
    Парсить DOCX файл
    
    Args:
        file_content: Байти DOCX файлу
        filename: Ім'я файлу
        
    Returns:
        Текстовий вміст DOCX
        
    Raises:
        ValueError: Якщо не вдалося розпарсити DOCX
    """
    try:
        from docx import Document
        import io
        
        docx_file = io.BytesIO(file_content)
        doc = Document(docx_file)
        
        text_parts = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        
        return "\n\n".join(text_parts)
    except ImportError:
        raise ValueError("Бібліотека python-docx не встановлена. Встановіть: pip install python-docx")
    except Exception as e:
        raise ValueError(f"Не вдалося розпарсити DOCX файл {filename}: {str(e)}")


async def parse_file(file_content: bytes, filename: str) -> str:
    """
    Універсальна функція для парсингу файлів різних форматів
    
    Args:
        file_content: Байти файлу
        filename: Ім'я файлу з розширенням
        
    Returns:
        Текстовий вміст файлу
        
    Raises:
        ValueError: Якщо формат файлу не підтримується або сталася помилка парсингу
    """
    filename_lower = filename.lower()
    
    if filename_lower.endswith('.pdf'):
        return await parse_pdf_file(file_content, filename)
    elif filename_lower.endswith(('.docx', '.doc')):
        return await parse_docx_file(file_content, filename)
    elif filename_lower.endswith(('.txt', '.md', '.text')):
        return await parse_text_file(file_content, filename)
    else:
        raise ValueError(f"Непідтримуваний формат файлу: {filename}. Підтримуються: PDF, DOCX, TXT, MD")

