import os
import logging
import asyncio
from typing import List, Dict, Any
from PIL import Image
import fitz  # PyMuPDF
import requests
import json
from io import BytesIO
import base64

from config import settings

logger = logging.getLogger(__name__)

class PDFProcessor:
    """PDF processor using dots.ocr for text extraction"""
    
    def __init__(self):
        self.dots_ocr_available = False
        self.fallback_to_pymupdf = True
        
        # Try to initialize dots.ocr
        try:
            self._init_dots_ocr()
        except Exception as e:
            logger.warning(f"Failed to initialize dots.ocr: {e}. Will use PyMuPDF as fallback.")
    
    def _init_dots_ocr(self):
        """Initialize dots.ocr model"""
        try:
            # For now, we'll use a simple approach with requests to a local vLLM server
            # In production, you might want to use the actual dots.ocr model directly
            logger.info("dots.ocr initialization - using fallback to PyMuPDF for now")
            # TODO: Implement actual dots.ocr integration when model is available
        except Exception as e:
            logger.error(f"Failed to initialize dots.ocr: {e}")
            raise
    
    async def extract_text(self, pdf_path: str) -> str:
        """Extract text from PDF using dots.ocr or fallback methods"""
        try:
            if self.dots_ocr_available:
                return await self._extract_with_dots_ocr(pdf_path)
            else:
                return await self._extract_with_pymupdf(pdf_path)
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {e}")
            # Try fallback method
            if not self.fallback_to_pymupdf:
                raise
            return await self._extract_with_pymupdf(pdf_path)
    
    async def _extract_with_dots_ocr(self, pdf_path: str) -> str:
        """Extract text using dots.ocr model"""
        logger.info(f"Extracting text with dots.ocr from: {pdf_path}")
        
        # Convert PDF pages to images
        images = await self._pdf_to_images(pdf_path)
        
        extracted_text = ""
        
        for page_num, image in enumerate(images):
            try:
                # Convert image to base64 for API call
                buffered = BytesIO()
                image.save(buffered, format="PNG")
                img_base64 = base64.b64encode(buffered.getvalue()).decode()
                
                # Call dots.ocr API (placeholder - implement actual API call)
                page_text = await self._call_dots_ocr_api(img_base64)
                
                extracted_text += f"\n\n--- Page {page_num + 1} ---\n\n"
                extracted_text += page_text
                
            except Exception as e:
                logger.error(f"Error processing page {page_num + 1}: {e}")
                continue
        
        return extracted_text.strip()
    
    async def _call_dots_ocr_api(self, image_base64: str) -> str:
        """Call dots.ocr API for text extraction"""
        # This is a placeholder implementation
        # In a real scenario, you would call the actual dots.ocr API
        
        # For now, return a placeholder
        # TODO: Implement actual dots.ocr API call
        return "[Text extracted with dots.ocr - placeholder implementation]"
    
    async def _extract_with_pymupdf(self, pdf_path: str) -> str:
        """Extract text using PyMuPDF as fallback"""
        logger.info(f"Extracting text with PyMuPDF from: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            extracted_text = ""
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                if text.strip():
                    extracted_text += f"\n\n--- Page {page_num + 1} ---\n\n"
                    extracted_text += text
                else:
                    # If no text found, try OCR on the page image
                    logger.info(f"No text found on page {page_num + 1}, attempting OCR")
                    pix = page.get_pixmap()
                    img_data = pix.tobytes("png")
                    
                    # Convert to PIL Image for potential OCR
                    image = Image.open(BytesIO(img_data))
                    
                    # For now, just add a placeholder
                    # In production, you might want to use tesseract or another OCR
                    extracted_text += f"\n\n--- Page {page_num + 1} (OCR) ---\n\n"
                    extracted_text += "[OCR text extraction would go here]"
            
            doc.close()
            return extracted_text.strip()
            
        except Exception as e:
            logger.error(f"Error with PyMuPDF extraction: {e}")
            raise
    
    async def _pdf_to_images(self, pdf_path: str) -> List[Image.Image]:
        """Convert PDF pages to PIL Images"""
        images = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
                img_data = pix.tobytes("png")
                image = Image.open(BytesIO(img_data))
                images.append(image)
            
            doc.close()
            return images
            
        except Exception as e:
            logger.error(f"Error converting PDF to images: {e}")
            raise
    
    def create_chunks(self, text: str) -> List[Dict[str, Any]]:
        """Split text into chunks for vector storage"""
        if not text.strip():
            return []
        
        # Simple chunking strategy
        chunks = []
        chunk_size = settings.CHUNK_SIZE
        overlap = settings.CHUNK_OVERLAP
        
        # Split by paragraphs first
        paragraphs = text.split('\n\n')
        current_chunk = ""
        chunk_id = 0
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed chunk size
            if len(current_chunk) + len(paragraph) > chunk_size and current_chunk:
                # Save current chunk
                chunks.append({
                    'id': chunk_id,
                    'content': current_chunk.strip(),
                    'metadata': {
                        'chunk_size': len(current_chunk),
                        'chunk_index': chunk_id
                    }
                })
                
                # Start new chunk with overlap
                if overlap > 0 and len(current_chunk) > overlap:
                    current_chunk = current_chunk[-overlap:] + "\n\n" + paragraph
                else:
                    current_chunk = paragraph
                
                chunk_id += 1
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append({
                'id': chunk_id,
                'content': current_chunk.strip(),
                'metadata': {
                    'chunk_size': len(current_chunk),
                    'chunk_index': chunk_id
                }
            })
        
        logger.info(f"Created {len(chunks)} chunks from text")
        return chunks
    
    def get_document_info(self, pdf_path: str) -> Dict[str, Any]:
        """Get basic information about the PDF document"""
        try:
            doc = fitz.open(pdf_path)
            info = {
                'page_count': len(doc),
                'metadata': doc.metadata,
                'file_size': os.path.getsize(pdf_path)
            }
            doc.close()
            return info
        except Exception as e:
            logger.error(f"Error getting document info: {e}")
            return {
                'page_count': 0,
                'metadata': {},
                'file_size': os.path.getsize(pdf_path) if os.path.exists(pdf_path) else 0
            }