from pydantic_settings import BaseSettings
from typing import Optional
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    # Ollama Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "deepseek-r1:1.5b"
    
    # Application Configuration
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8000
    STREAMLIT_PORT: int = 8501
    
    # File Upload Configuration
    MAX_FILE_SIZE: str = "50MB"
    UPLOAD_DIR: str = "./uploads"
    VECTOR_DB_DIR: str = "./vector_db"
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # HuggingFace Configuration
    HF_TOKEN: Optional[str] = None
    DOTS_OCR_MODEL: str = "rednote-hilab/dots.ocr"
    
    # RAG Configuration
    TOP_K_RESULTS: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    
    # Streaming Configuration
    STREAM_TIMEOUT: int = 30
    MAX_TOKENS: int = 2048
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Create global settings instance
settings = Settings()

# Validate required settings
def validate_settings():
    """Validate critical settings"""
    errors = []
    
    # Check if upload directory exists or can be created
    try:
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    except Exception as e:
        errors.append(f"Cannot create upload directory: {e}")
    
    # Check if vector db directory exists or can be created
    try:
        os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
    except Exception as e:
        errors.append(f"Cannot create vector database directory: {e}")
    
    if errors:
        raise ValueError("Configuration validation failed:\n" + "\n".join(errors))

# Validate on import
validate_settings()