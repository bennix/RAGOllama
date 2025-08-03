
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import os
import json
import asyncio
from typing import List, Optional
import logging
from datetime import datetime
from config import settings
from pdf_processor import PDFProcessor
from vector_store import VectorStore
from ollama_client import OllamaClient

# Configure logging
logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    # Startup
    logger.info("Starting dotOCR RAG System...")
    
    # Create necessary directories
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
    
    # Initialize vector store
    await vector_store.initialize()
    
    # Test Ollama connection
    try:
        await ollama_client.test_connection()
        logger.info("Ollama connection successful")
    except Exception as e:
        logger.error(f"Failed to connect to Ollama: {e}")
        raise
    
    logger.info("dotOCR RAG System started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down dotOCR RAG System...")
    await ollama_client.close()
    logger.info("dotOCR RAG System shutdown complete")

# Create FastAPI app
app = FastAPI(
    title="dotOCR RAG System",
    description="基于 dots.ocr 和 Ollama deepseek-r1:1.5b 的 PDF RAG 系统",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
pdf_processor = PDFProcessor()
vector_store = VectorStore()
ollama_client = OllamaClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    # Startup
    logger.info("Starting dotOCR RAG System...")
    
    # Create necessary directories
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
    
    # Initialize vector store
    await vector_store.initialize()
    
    # Test Ollama connection
    try:
        await ollama_client.test_connection()
        logger.info("Ollama connection successful")
    except Exception as e:
        logger.error(f"Failed to connect to Ollama: {e}")
        raise
    
    logger.info("dotOCR RAG System started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down dotOCR RAG System...")
    await ollama_client.close()
    logger.info("dotOCR RAG System shutdown complete")

# Pydantic models
class QueryRequest(BaseModel):
    question: str
    document_id: Optional[str] = None
    stream: bool = True
    max_tokens: int = 2048

class DocumentInfo(BaseModel):
    id: str
    filename: str
    upload_time: str
    page_count: int
    status: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    document_id: Optional[str] = None
    processing_time: float

@app.get("/")
async def root():
    return {
        "message": "dotOCR RAG System API",
        "version": "1.0.0",
        "status": "running"
    }

@app.post("/upload", response_model=DocumentInfo)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload and process a PDF document"""
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Check file size
    file_size = 0
    content = await file.read()
    file_size = len(content)
    
    if file_size > 50 * 1024 * 1024:  # 50MB limit
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 50MB")
    
    # Generate document ID
    doc_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
    
    # Save file
    file_path = os.path.join(settings.UPLOAD_DIR, doc_id)
    with open(file_path, "wb") as f:
        f.write(content)
    
    # Create document info
    doc_info = DocumentInfo(
        id=doc_id,
        filename=file.filename,
        upload_time=datetime.now().isoformat(),
        page_count=0,  # Will be updated after processing
        status="processing"
    )
    
    # Process document in background
    background_tasks.add_task(process_document_background, doc_id, file_path)
    
    return doc_info

async def process_document_background(doc_id: str, file_path: str):
    """Background task to process uploaded document"""
    try:
        logger.info(f"Processing document: {doc_id}")
        
        # Extract text using dots.ocr
        extracted_text = await pdf_processor.extract_text(file_path)
        
        # Create chunks and embeddings
        chunks = pdf_processor.create_chunks(extracted_text)
        
        # Store in vector database
        await vector_store.add_document(doc_id, chunks)
        
        logger.info(f"Document processed successfully: {doc_id}")
        
    except Exception as e:
        logger.error(f"Error processing document {doc_id}: {e}")
        # Update document status to failed
        # In a real application, you'd want to store this in a database

@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all uploaded documents"""
    documents = []
    
    if os.path.exists(settings.UPLOAD_DIR):
        for filename in os.listdir(settings.UPLOAD_DIR):
            if filename.endswith('.pdf'):
                file_path = os.path.join(settings.UPLOAD_DIR, filename)
                stat = os.stat(file_path)
                
                doc_info = DocumentInfo(
                    id=filename,
                    filename=filename.split('_', 2)[-1] if '_' in filename else filename,
                    upload_time=datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    page_count=0,  # Would need to be stored separately
                    status="processed"
                )
                documents.append(doc_info)
    
    return documents

@app.post("/query")
async def query_documents(request: QueryRequest):
    """Query documents using RAG"""
    start_time = asyncio.get_event_loop().time()
    
    try:
        # Search relevant chunks
        relevant_chunks = await vector_store.search(
            request.question,
            document_id=request.document_id,
            top_k=settings.TOP_K_RESULTS
        )
        
        if not relevant_chunks:
            raise HTTPException(
                status_code=404,
                detail="No relevant content found in the documents"
            )
        
        # Prepare context for the LLM
        context = "\n\n".join([chunk['content'] for chunk in relevant_chunks])
        
        # Generate response
        if request.stream:
            return StreamingResponse(
                ollama_client.stream_query(
                    question=request.question,
                    context=context,
                    max_tokens=request.max_tokens
                ),
                media_type="text/plain"
            )
        else:
            answer = await ollama_client.query(
                question=request.question,
                context=context,
                max_tokens=request.max_tokens
            )
            
            processing_time = asyncio.get_event_loop().time() - start_time
            
            return QueryResponse(
                answer=answer,
                sources=relevant_chunks,
                document_id=request.document_id,
                processing_time=processing_time
            )
    
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its embeddings"""
    try:
        # Delete file
        file_path = os.path.join(settings.UPLOAD_DIR, doc_id)
        if os.path.exists(file_path):
            os.remove(file_path)
        
        # Delete from vector store
        await vector_store.delete_document(doc_id)
        
        return {"message": f"Document {doc_id} deleted successfully"}
    
    except Exception as e:
        logger.error(f"Error deleting document {doc_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test Ollama connection
        await ollama_client.test_connection()
        
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "ollama": "connected",
                "vector_store": "initialized"
            }
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "timestamp": datetime.now().isoformat(),
            "error": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=True
    )