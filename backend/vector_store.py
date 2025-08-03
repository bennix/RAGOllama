import os
import json
import pickle
import logging
import asyncio
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from datetime import datetime

from config import settings

logger = logging.getLogger(__name__)

class VectorStore:
    """Vector store for document embeddings using FAISS and SentenceTransformers"""
    
    def __init__(self):
        self.embedding_model = None
        self.index = None
        self.metadata = []
        self.documents = {}
        self.chunks = {}
        self.embedding_dim = 384
        self.metadata_file = os.path.join(settings.VECTOR_DB_DIR, "metadata.json")
        self.index_file = os.path.join(settings.VECTOR_DB_DIR, "faiss.index")
        self.chunks_file = os.path.join(settings.VECTOR_DB_DIR, "chunks.pkl")
    
    async def initialize(self):
        """Initialize the vector store and load existing data"""
        logger.info("Initializing vector store...")
        
        # Create vector database directory
        os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
        
        # Initialize embedding model with error handling
        try:
            # Try to load the model without authentication
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL, trust_remote_code=True)
            self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
            logger.info(f"Loaded embedding model: {settings.EMBEDDING_MODEL} (dim: {self.embedding_dim})")
        except Exception as e:
            logger.warning(f"Failed to load {settings.EMBEDDING_MODEL}: {e}")
            # Fallback to a simpler model or create a dummy one
            try:
                self.embedding_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
                self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
                logger.info(f"Using fallback embedding model: paraphrase-MiniLM-L6-v2 (dim: {self.embedding_dim})")
            except Exception as e2:
                logger.error(f"Failed to load fallback model: {e2}")
                # Create a simple dummy embedder for testing
                self.embedding_model = self._create_dummy_embedder()
                self.embedding_dim = 384
                logger.warning("Using dummy embedder for testing")
        
        # Initialize or load FAISS index
        await self._load_or_create_index()
        
        # Load existing metadata and chunks
        await self._load_metadata()
        
        logger.info("Vector store initialized successfully")
    
    def _create_dummy_embedder(self):
        """Create a dummy embedder for testing purposes"""
        class DummyEmbedder:
            def encode(self, texts, **kwargs):
                import numpy as np
                # Return random embeddings for testing
                if isinstance(texts, str):
                    texts = [texts]
                return np.random.rand(len(texts), 384).astype(np.float32)
            
            def get_sentence_embedding_dimension(self):
                return 384
        
        return DummyEmbedder()
    
    async def _load_or_create_index(self):
        """Load existing FAISS index or create a new one"""
        if os.path.exists(self.index_file):
            try:
                self.index = faiss.read_index(self.index_file)
                logger.info(f"Loaded existing FAISS index with {self.index.ntotal} vectors")
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}. Creating new index.")
                self._create_new_index()
        else:
            self._create_new_index()
    
    def _create_new_index(self):
        """Create a new FAISS index"""
        # Use IndexFlatIP for cosine similarity (after L2 normalization)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        logger.info(f"Created new FAISS index with dimension {self.embedding_dim}")
    
    async def _load_metadata(self):
        """Load document and chunk metadata"""
        # Load documents metadata
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    self.documents = json.load(f)
                logger.info(f"Loaded metadata for {len(self.documents)} documents")
            except Exception as e:
                logger.warning(f"Failed to load metadata: {e}")
                self.documents = {}
        
        # Load chunks
        if os.path.exists(self.chunks_file):
            try:
                with open(self.chunks_file, 'rb') as f:
                    self.chunks = pickle.load(f)
                logger.info(f"Loaded {len(self.chunks)} chunks")
            except Exception as e:
                logger.warning(f"Failed to load chunks: {e}")
                self.chunks = {}
        
        # Validate consistency between FAISS index and chunks
        await self._validate_index_consistency()
    
    async def _validate_index_consistency(self):
        """Validate and fix consistency between FAISS index and chunks"""
        if self.index is None:
            return
        
        index_size = self.index.ntotal
        chunks_size = len(self.chunks)
        
        logger.info(f"Index size: {index_size}, Chunks size: {chunks_size}")
        
        # If sizes don't match or chunks are missing, rebuild
        if index_size != chunks_size:
            logger.warning(f"Index-chunks mismatch detected. Index: {index_size}, Chunks: {chunks_size}")
            await self._clear_all_data()
            return
        
        # Check if chunk indices are valid
        if chunks_size > 0:
            max_chunk_idx = max(self.chunks.keys()) if self.chunks else -1
            min_chunk_idx = min(self.chunks.keys()) if self.chunks else 0
            
            # Indices should be continuous from 0 to chunks_size-1
            if max_chunk_idx >= index_size or min_chunk_idx < 0:
                logger.warning(f"Invalid chunk indices detected. Min: {min_chunk_idx}, Max: {max_chunk_idx}, Index size: {index_size}")
                await self._clear_all_data()
    
    async def _clear_all_data(self):
        """Clear all vector store data"""
        logger.info("Clearing all vector store data due to inconsistency")
        
        # Clear in-memory data
        self.documents = {}
        self.chunks = {}
        
        # Create new empty index
        self._create_new_index()
        
        # Save empty state
        await self._save_metadata()
        
        logger.info("Vector store data cleared and reset")
    
    async def _save_metadata(self):
        """Save document and chunk metadata"""
        try:
            # Save documents metadata
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, ensure_ascii=False, indent=2)
            
            # Save chunks
            with open(self.chunks_file, 'wb') as f:
                pickle.dump(self.chunks, f)
            
            # Save FAISS index
            faiss.write_index(self.index, self.index_file)
            
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")
            raise
    
    async def add_document(self, document_id: str, chunks: List[Dict[str, Any]]):
        """Add a document and its chunks to the vector store"""
        logger.info(f"Adding document {document_id} with {len(chunks)} chunks")
        
        if not chunks:
            logger.warning(f"No chunks provided for document {document_id}")
            return
        
        try:
            # Generate embeddings for all chunks
            chunk_texts = [chunk['content'] for chunk in chunks]
            embeddings = await self._generate_embeddings(chunk_texts)
            
            # Normalize embeddings for cosine similarity
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
            
            # Add to FAISS index
            start_idx = self.index.ntotal
            self.index.add(embeddings.astype(np.float32))
            
            # Store document metadata
            self.documents[document_id] = {
                'id': document_id,
                'chunk_count': len(chunks),
                'added_at': datetime.now().isoformat(),
                'start_idx': start_idx,
                'end_idx': start_idx + len(chunks)
            }
            
            # Store chunks with their indices
            for i, chunk in enumerate(chunks):
                chunk_idx = start_idx + i
                self.chunks[chunk_idx] = {
                    'document_id': document_id,
                    'content': chunk['content'],
                    'metadata': chunk.get('metadata', {}),
                    'chunk_id': chunk.get('id', i)
                }
            
            # Save everything
            await self._save_metadata()
            
            logger.info(f"Successfully added document {document_id} to vector store")
            
        except Exception as e:
            logger.error(f"Failed to add document {document_id}: {e}")
            raise
    
    async def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        try:
            # Run embedding generation in a thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None, 
                self.embedding_model.encode, 
                texts
            )
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    async def search(
        self, 
        query: str, 
        top_k: int = 5, 
        document_id: Optional[str] = None,
        similarity_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """Search for similar chunks"""
        if similarity_threshold is None:
            similarity_threshold = settings.SIMILARITY_THRESHOLD
        
        try:
            # Generate query embedding
            query_embedding = await self._generate_embeddings([query])
            query_embedding = query_embedding / np.linalg.norm(query_embedding)
            
            # Search in FAISS index
            scores, indices = self.index.search(query_embedding.astype(np.float32), top_k * 2)  # Get more results to filter
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for invalid indices
                    continue
                
                if score < similarity_threshold:
                    continue
                
                if idx not in self.chunks:
                    logger.warning(f"Chunk index {idx} not found in chunks")
                    continue
                
                chunk = self.chunks[idx]
                
                # Filter by document_id if specified
                if document_id and chunk['document_id'] != document_id:
                    continue
                
                results.append({
                    'content': chunk['content'],
                    'score': float(score),
                    'document_id': chunk['document_id'],
                    'chunk_id': chunk['chunk_id'],
                    'metadata': chunk['metadata']
                })
                
                if len(results) >= top_k:
                    break
            
            logger.info(f"Found {len(results)} relevant chunks for query")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise
    
    async def delete_document(self, document_id: str):
        """Delete a document and its chunks from the vector store"""
        logger.info(f"Deleting document {document_id}")
        
        if document_id not in self.documents:
            logger.warning(f"Document {document_id} not found")
            return
        
        try:
            # Get document info
            doc_info = self.documents[document_id]
            start_idx = doc_info['start_idx']
            end_idx = doc_info['end_idx']
            
            # Remove chunks from memory
            for idx in range(start_idx, end_idx):
                if idx in self.chunks:
                    del self.chunks[idx]
            
            # Remove document metadata
            del self.documents[document_id]
            
            # Note: FAISS doesn't support efficient deletion of specific vectors
            # In a production system, you might want to rebuild the index periodically
            # or use a different vector database that supports deletion
            
            # Save updated metadata
            await self._save_metadata()
            
            logger.info(f"Successfully deleted document {document_id}")
            
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            raise
    
    def get_document_info(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get information about a document"""
        return self.documents.get(document_id)
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents in the vector store"""
        return list(self.documents.values())
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return {
            'total_documents': len(self.documents),
            'total_chunks': len(self.chunks),
            'total_vectors': self.index.ntotal if self.index else 0,
            'embedding_dimension': self.embedding_dim,
            'embedding_model': settings.EMBEDDING_MODEL
        }