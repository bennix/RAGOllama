"""dotOCR RAG System Backend

A RAG (Retrieval-Augmented Generation) system that combines:
- dots.ocr for advanced PDF text extraction
- Ollama deepseek-r1:1.5b for intelligent question answering
- FAISS for efficient vector similarity search
- FastAPI for high-performance API endpoints
"""

__version__ = "1.0.0"
__author__ = "dotOCR RAG Team"

from .config import settings
from .pdf_processor import PDFProcessor
from .vector_store import VectorStore
from .ollama_client import OllamaClient

__all__ = [
    "settings",
    "PDFProcessor",
    "VectorStore",
    "OllamaClient"
]