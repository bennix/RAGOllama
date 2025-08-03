import asyncio
import json
import logging
from typing import AsyncGenerator, Dict, Any, Optional, List
import httpx
from datetime import datetime

from config import settings

logger = logging.getLogger(__name__)

class OllamaClient:
    """Client for interacting with Ollama API"""
    
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL
        self.timeout = settings.STREAM_TIMEOUT
        self.client = httpx.AsyncClient(timeout=self.timeout)
    
    async def test_connection(self) -> bool:
        """Test connection to Ollama server"""
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            
            # Check if our model is available
            models = response.json()
            available_models = [model['name'] for model in models.get('models', [])]
            
            if self.model not in available_models:
                logger.warning(f"Model {self.model} not found. Available models: {available_models}")
                return False
            
            logger.info(f"Successfully connected to Ollama. Model {self.model} is available.")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            raise
    
    def _create_prompt(self, question: str, context: str) -> str:
        """Create a prompt for the RAG system"""
        prompt = f"""你是一个专业的文档问答助手。请基于以下提供的文档内容回答用户的问题。

文档内容：
{context}

用户问题：{question}

请根据文档内容提供准确、详细的回答。如果文档中没有相关信息，请明确说明。回答请使用 Markdown 格式。

回答："""
        return prompt
    
    async def query(
        self, 
        question: str, 
        context: str, 
        max_tokens: int = None,
        temperature: float = 0.7
    ) -> str:
        """Send a non-streaming query to Ollama"""
        if max_tokens is None:
            max_tokens = settings.MAX_TOKENS
        
        prompt = self._create_prompt(question, context)
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
                "top_k": 40
            }
        }
        
        try:
            logger.info(f"Sending query to Ollama model: {self.model}")
            
            response = await self.client.post(
                f"{self.base_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            answer = result.get('response', '')
            
            logger.info(f"Received response from Ollama (length: {len(answer)})")
            return answer
            
        except Exception as e:
            logger.error(f"Error querying Ollama: {e}")
            raise
    
    async def stream_query(
        self, 
        question: str, 
        context: str, 
        max_tokens: int = None,
        temperature: float = 0.7
    ) -> AsyncGenerator[str, None]:
        """Send a streaming query to Ollama"""
        if max_tokens is None:
            max_tokens = settings.MAX_TOKENS
        
        prompt = self._create_prompt(question, context)
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
                "top_k": 40
            }
        }
        
        try:
            logger.info(f"Starting streaming query to Ollama model: {self.model}")
            
            async with self.client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json=payload
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            
                            if 'response' in data:
                                chunk = data['response']
                                if chunk:
                                    yield chunk
                            
                            # Check if generation is done
                            if data.get('done', False):
                                logger.info("Streaming completed")
                                break
                                
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse JSON line: {line}, error: {e}")
                            continue
            
        except Exception as e:
            logger.error(f"Error in streaming query: {e}")
            yield f"\n\n**错误**: 生成回答时出现问题: {str(e)}"
    
    async def chat(
        self,
        messages: list,
        max_tokens: int = None,
        temperature: float = 0.7,
        stream: bool = False
    ) -> str | AsyncGenerator[str, None]:
        """Send a chat request to Ollama"""
        if max_tokens is None:
            max_tokens = settings.MAX_TOKENS
        
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
                "top_k": 40
            }
        }
        
        try:
            if stream:
                return self._stream_chat(payload)
            else:
                response = await self.client.post(
                    f"{self.base_url}/api/chat",
                    json=payload
                )
                response.raise_for_status()
                
                result = response.json()
                return result.get('message', {}).get('content', '')
                
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            raise
    
    async def _stream_chat(self, payload: dict) -> AsyncGenerator[str, None]:
        """Handle streaming chat response"""
        try:
            async with self.client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload
            ) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            
                            if 'message' in data and 'content' in data['message']:
                                chunk = data['message']['content']
                                if chunk:
                                    yield chunk
                            
                            if data.get('done', False):
                                break
                                
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse JSON line: {line}, error: {e}")
                            continue
        
        except Exception as e:
            logger.error(f"Error in streaming chat: {e}")
            yield f"\n\n**错误**: 生成回答时出现问题: {str(e)}"
    
    async def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        try:
            response = await self.client.post(
                f"{self.base_url}/api/show",
                json={"name": self.model}
            )
            response.raise_for_status()
            return response.json()
            
        except Exception as e:
            logger.error(f"Error getting model info: {e}")
            return {}
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """List available models"""
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            
            result = response.json()
            return result.get('models', [])
            
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []
    
    async def close(self):
        """Close the HTTP client"""
        await self.client.aclose()
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        try:
            asyncio.create_task(self.close())
        except:
            pass