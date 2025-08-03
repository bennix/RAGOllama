# dotOCR RAG系统技术详解

## 目录

1. [系统概述](#1-系统概述)
2. [架构设计](#2-架构设计)
3. [文档处理与切分](#3-文档处理与切分)
4. [向量化与嵌入模型](#4-向量化与嵌入模型)
5. [检索策略](#5-检索策略)
6. [生成模型与Prompt工程](#6-生成模型与prompt工程)
7. [系统集成与API设计](#7-系统集成与api设计)
8. [性能优化与监控](#8-性能优化与监控)
9. [评估与改进](#9-评估与改进)
10. [部署与运维](#10-部署与运维)
11. [总结与展望](#11-总结与展望)

---

## 1. 系统概述

### 1.1 什么是RAG系统

RAG（Retrieval-Augmented Generation）是一种结合了信息检索和文本生成的AI架构模式。它通过以下步骤工作：

1. **文档索引**：将知识库文档切分成小块（chunks），转换为向量并存储
2. **检索阶段**：根据用户查询，从向量数据库中检索相关文档片段
3. **生成阶段**：将检索到的上下文与用户问题一起输入大语言模型，生成答案

### 1.2 dotOCR RAG系统特点

本系统是基于以下技术栈构建的PDF文档问答系统：

- **OCR技术**：dots.ocr模型，专门用于PDF文档的文本提取
- **向量数据库**：FAISS（Facebook AI Similarity Search）
- **嵌入模型**：sentence-transformers/all-MiniLM-L6-v2
- **大语言模型**：Ollama deepseek-r1:1.5b
- **后端框架**：FastAPI（异步Web框架）
- **前端界面**：Streamlit（快速原型开发）

### 1.3 系统工作流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant F as 前端界面
    participant B as 后端API
    participant V as 向量存储
    participant L as LLM
    
    U->>F: 上传PDF文档
    F->>B: POST /upload
    B->>B: PDF文本提取
    B->>B: 文档切分
    B->>V: 向量化存储
    B->>F: 返回文档信息
    
    U->>F: 提出问题
    F->>B: POST /query
    B->>V: 向量检索
    V->>B: 返回相关chunks
    B->>L: 构建prompt并查询
    L->>B: 流式返回答案
    B->>F: 流式响应
    F->>U: 显示答案
```

---

## 2. 架构设计

### 2.1 整体架构

系统采用微服务架构，主要包含以下组件：

```
┌─────────────────────────────────────────────────────────────┐
│                        前端层                               │
│  ┌─────────────────┐    ┌─────────────────┐                │
│  │   文档管理      │    │   问答界面      │                │
│  │  (上传/删除)    │    │  (聊天交互)     │                │
│  └─────────────────┘    └─────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼ HTTP API
┌─────────────────────────────────────────────────────────────┐
│                        后端层                               │
│  ┌─────────────────┐    ┌─────────────────┐                │
│  │   文档处理      │    │   查询处理      │                │
│  │  (PDF解析)      │    │  (检索+生成)    │                │
│  └─────────────────┘    └─────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        存储层                               │
│  ┌─────────────────┐    ┌─────────────────┐                │
│  │   向量数据库    │    │   文件存储      │                │
│  │   (FAISS)       │    │  (本地磁盘)     │                │
│  └─────────────────┘    └─────────────────┘                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                        推理层                               │
│  ┌─────────────────┐    ┌─────────────────┐                │
│  │   嵌入模型      │    │   生成模型      │                │
│  │ (SentenceTransf)│    │   (Ollama)      │                │
│  └─────────────────┘    └─────────────────┘                │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 核心模块详解

#### 2.2.1 PDF处理器 (pdf_processor.py)

**职责**：
- PDF文档的文本提取
- 文档内容的智能切分
- 支持OCR和传统PDF解析

**关键特性**：
```python
class PDFProcessor:
    def __init__(self):
        self.dots_ocr_available = False
        self.fallback_to_pymupdf = True
    
    async def extract_text(self, pdf_path: str) -> str:
        """提取PDF文本，支持多种方式"""
        try:
            if self.dots_ocr_available:
                return await self._extract_with_dots_ocr(pdf_path)
            else:
                return await self._extract_with_pymupdf(pdf_path)
        except Exception as e:
            # 自动降级到备用方案
            return await self._extract_with_pymupdf(pdf_path)
```

#### 2.2.2 向量存储 (vector_store.py)

**职责**：
- 文档向量化和索引构建
- 语义相似度检索
- 数据持久化和一致性保证

**核心技术**：
```python
class VectorStore:
    def __init__(self):
        self.embedding_model = None  # SentenceTransformer模型
        self.index = None           # FAISS索引
        self.metadata = []          # 文档元数据
        self.chunks = {}            # chunk内容映射
        self.embedding_dim = 384    # 向量维度
```

#### 2.2.3 Ollama客户端 (ollama_client.py)

**职责**：
- 与Ollama服务的通信
- Prompt模板管理
- 流式响应处理

**实现特点**：
```python
class OllamaClient:
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL
        self.client = httpx.AsyncClient(timeout=30)
    
    async def stream_query(self, question: str, context: str):
        """流式查询，实时返回生成内容"""
        # 支持实时流式响应
```

### 2.3 配置管理

系统使用Pydantic进行配置管理，支持环境变量和配置文件：

```python
# config.py
class Settings(BaseSettings):
    # Ollama配置
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "deepseek-r1:1.5b"
    
    # 嵌入模型配置
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # 检索配置
    TOP_K_RESULTS: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    
    # 文件配置
    MAX_FILE_SIZE: str = "50MB"
    UPLOAD_DIR: str = "./uploads"
    VECTOR_DB_DIR: str = "./vector_db"
    
    class Config:
        env_file = ".env"
        case_sensitive = True
```

---

## 3. 文档处理与切分

### 3.1 PDF文本提取技术

#### 3.1.1 dots.ocr集成

dots.ocr是专门针对文档OCR优化的模型，特别适合处理扫描版PDF和图像化文档。

**技术原理**：
1. **PDF转图像**：将PDF页面转换为高分辨率图像
2. **OCR识别**：使用深度学习模型进行文字识别
3. **版面分析**：保持原始文档的结构和格式

**实现细节**：
```python
async def _extract_with_dots_ocr(self, pdf_path: str) -> str:
    """使用dots.ocr提取文本"""
    logger.info(f"Extracting text with dots.ocr from: {pdf_path}")
    
    # 1. PDF转图像
    images = await self._pdf_to_images(pdf_path)
    
    extracted_text = ""
    
    for page_num, image in enumerate(images):
        try:
            # 2. 图像转base64
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            
            # 3. 调用OCR API
            page_text = await self._call_dots_ocr_api(img_base64)
            
            extracted_text += f"\n\n--- Page {page_num + 1} ---\n\n"
            extracted_text += page_text
            
        except Exception as e:
            logger.error(f"Error processing page {page_num + 1}: {e}")
            continue
    
    return extracted_text.strip()

async def _pdf_to_images(self, pdf_path: str) -> List[Image.Image]:
    """将PDF转换为图像列表"""
    images = []
    try:
        doc = fitz.open(pdf_path)
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            
            # 设置高分辨率渲染
            mat = fitz.Matrix(2.0, 2.0)  # 2倍缩放提高清晰度
            pix = page.get_pixmap(matrix=mat)
            
            # 转换为PIL Image
            img_data = pix.tobytes("ppm")
            img = Image.open(BytesIO(img_data))
            images.append(img)
        
        doc.close()
        return images
        
    except Exception as e:
        logger.error(f"Error converting PDF to images: {e}")
        raise
```

#### 3.1.2 PyMuPDF备用方案

对于文本型PDF，使用PyMuPDF进行快速文本提取：

```python
async def _extract_with_pymupdf(self, pdf_path: str) -> str:
    """使用PyMuPDF提取文本"""
    logger.info(f"Extracting text with PyMuPDF from: {pdf_path}")
    
    try:
        doc = fitz.open(pdf_path)
        extracted_text = ""
        
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            
            # 提取文本
            text = page.get_text()
            
            # 清理和格式化
            text = self._clean_text(text)
            
            extracted_text += f"\n\n--- Page {page_num + 1} ---\n\n"
            extracted_text += text
        
        doc.close()
        return extracted_text.strip()
        
    except Exception as e:
        logger.error(f"Error extracting text with PyMuPDF: {e}")
        raise

def _clean_text(self, text: str) -> str:
    """清理提取的文本"""
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    
    # 移除特殊字符
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)
    
    # 恢复段落结构
    text = re.sub(r'\. ([A-Z])', r'.\n\n\1', text)
    
    return text.strip()
```

### 3.2 文档切分策略详解

#### 3.2.1 切分算法设计

文档切分是RAG系统中的关键步骤，直接影响检索质量。本系统采用**固定大小+段落边界**的混合策略。

**设计原则**：
1. **语义完整性**：优先保持段落完整，避免截断语义单元
2. **大小一致性**：控制chunk大小在合理范围内，便于向量化
3. **上下文连续性**：通过重叠窗口保持上下文信息
4. **处理效率**：算法简单高效，适合大规模文档处理

**核心参数**：
```python
# 在config.py中定义
CHUNK_SIZE = 1000      # 目标chunk大小（字符数）
CHUNK_OVERLAP = 200    # 重叠窗口大小（字符数）
```

#### 3.2.2 切分算法实现

```python
def create_chunks(self, text: str) -> List[Dict[str, Any]]:
    """智能文档切分算法"""
    if not text.strip():
        return []
    
    chunks = []
    chunk_size = settings.CHUNK_SIZE
    overlap = settings.CHUNK_OVERLAP
    
    # 第一步：按段落分割
    paragraphs = text.split('\n\n')
    current_chunk = ""
    chunk_id = 0
    
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        
        # 第二步：检查是否需要创建新chunk
        potential_chunk = current_chunk + "\n\n" + paragraph if current_chunk else paragraph
        
        if len(potential_chunk) > chunk_size and current_chunk:
            # 保存当前chunk
            chunk_data = self._create_chunk_data(current_chunk, chunk_id)
            chunks.append(chunk_data)
            
            # 第三步：创建重叠窗口
            if overlap > 0 and len(current_chunk) > overlap:
                # 取当前chunk的末尾部分作为下一个chunk的开头
                overlap_text = self._extract_overlap(current_chunk, overlap)
                current_chunk = overlap_text + "\n\n" + paragraph
            else:
                current_chunk = paragraph
            
            chunk_id += 1
        else:
            current_chunk = potential_chunk
    
    # 第四步：处理最后一个chunk
    if current_chunk.strip():
        chunk_data = self._create_chunk_data(current_chunk, chunk_id)
        chunks.append(chunk_data)
    
    logger.info(f"Created {len(chunks)} chunks from text (avg size: {self._calculate_avg_size(chunks)})")
    return chunks

def _create_chunk_data(self, content: str, chunk_id: int) -> Dict[str, Any]:
    """创建chunk数据结构"""
    return {
        'id': chunk_id,
        'content': content.strip(),
        'metadata': {
            'chunk_size': len(content),
            'chunk_index': chunk_id,
            'word_count': len(content.split()),
            'created_at': datetime.now().isoformat()
        }
    }

def _extract_overlap(self, text: str, overlap_size: int) -> str:
    """智能提取重叠文本"""
    if len(text) <= overlap_size:
        return text
    
    # 尝试在句子边界处切分
    sentences = text.split('。')
    if len(sentences) > 1:
        # 从末尾开始累积句子，直到达到overlap_size
        overlap_text = ""
        for sentence in reversed(sentences[:-1]):  # 排除最后一个空元素
            potential_overlap = sentence + "。" + overlap_text
            if len(potential_overlap) > overlap_size:
                break
            overlap_text = potential_overlap
        
        if overlap_text:
            return overlap_text
    
    # 如果无法按句子切分，则按字符切分
    return text[-overlap_size:]

def _calculate_avg_size(self, chunks: List[Dict[str, Any]]) -> int:
    """计算平均chunk大小"""
    if not chunks:
        return 0
    total_size = sum(len(chunk['content']) for chunk in chunks)
    return total_size // len(chunks)
```

#### 3.2.3 切分策略的优势与局限

**优势**：
1. **保持语义完整性**：按段落切分避免了句子被截断
2. **处理效率高**：算法复杂度低，适合大规模处理
3. **重叠窗口**：确保重要信息不会因切分而丢失
4. **灵活配置**：可根据文档类型调整参数

**局限性**：
1. **段落长度不均**：某些段落可能过长或过短
2. **缺乏语义理解**：无法识别语义边界
3. **固定窗口大小**：无法根据内容动态调整

**改进方向**：
```python
# 建议的语义切分实现
class SemanticChunker:
    def __init__(self):
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.similarity_threshold = 0.7
    
    def semantic_split(self, text: str) -> List[str]:
        """基于语义相似度的智能切分"""
        sentences = self._split_sentences(text)
        
        # 计算句子间相似度
        embeddings = self.sentence_model.encode(sentences)
        similarities = self._calculate_similarities(embeddings)
        
        # 在相似度低的地方切分
        split_points = self._find_split_points(similarities)
        
        return self._create_chunks_from_splits(sentences, split_points)
```

---

## 4. 向量化与嵌入模型

### 4.1 嵌入模型选择与配置

#### 4.1.1 模型选择策略

本系统采用分层降级策略，确保在不同环境下都能正常运行：

```python
# 模型优先级列表
MODEL_PRIORITY = [
    "sentence-transformers/all-MiniLM-L6-v2",    # 主模型
    "paraphrase-MiniLM-L6-v2",                   # 备用模型
    "dummy_embedder"                              # 测试模型
]
```

**模型特性对比**：

| 特性 | all-MiniLM-L6-v2 | paraphrase-MiniLM-L6-v2 | 虚拟嵌入器 |
|------|------------------|--------------------------|------------|
| **维度** | 384 | 384 | 384 |
| **模型大小** | ~90MB | ~90MB | 0MB |
| **语言支持** | 多语言（50+） | 英语为主 | 无 |
| **训练数据** | 多任务学习 | 释义数据 | 随机生成 |
| **适用场景** | 通用文档检索 | 语义相似性 | 开发测试 |
| **推理速度** | 中等 | 快 | 极快 |
| **内存占用** | 中等 | 中等 | 极低 |

#### 4.1.2 模型初始化实现

```python
async def initialize(self):
    """初始化向量存储和嵌入模型"""
    logger.info("Initializing vector store...")
    
    # 创建向量数据库目录
    os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
    
    # 尝试加载嵌入模型
    await self._initialize_embedding_model()
    
    # 初始化FAISS索引
    await self._load_or_create_index()
    
    # 加载现有数据
    await self._load_metadata()
    
    logger.info("Vector store initialized successfully")

async def _initialize_embedding_model(self):
    """初始化嵌入模型，支持多级降级"""
    models_to_try = [
        settings.EMBEDDING_MODEL,
        'paraphrase-MiniLM-L6-v2',
        'dummy'
    ]
    
    for model_name in models_to_try:
        try:
            if model_name == 'dummy':
                self.embedding_model = self._create_dummy_embedder()
                self.embedding_dim = 384
                logger.warning("Using dummy embedder for testing")
                break
            else:
                # 尝试加载真实模型
                self.embedding_model = SentenceTransformer(
                    model_name, 
                    trust_remote_code=True
                )
                self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
                logger.info(f"Loaded embedding model: {model_name} (dim: {self.embedding_dim})")
                break
                
        except Exception as e:
            logger.warning(f"Failed to load {model_name}: {e}")
            continue
    
    if self.embedding_model is None:
        raise RuntimeError("Failed to initialize any embedding model")

def _create_dummy_embedder(self):
    """创建虚拟嵌入器用于测试"""
    class DummyEmbedder:
        def __init__(self):
            self.dimension = 384
            # 使用固定种子确保结果可重现
            np.random.seed(42)
        
        def encode(self, texts, **kwargs):
            """生成虚拟嵌入向量"""
            if isinstance(texts, str):
                texts = [texts]
            
            # 基于文本内容生成确定性的"随机"向量
            embeddings = []
            for text in texts:
                # 使用文本哈希作为种子
                seed = hash(text) % (2**32)
                np.random.seed(seed)
                
                # 生成归一化的随机向量
                vector = np.random.randn(self.dimension).astype(np.float32)
                vector = vector / np.linalg.norm(vector)
                embeddings.append(vector)
            
            return np.array(embeddings)
        
        def get_sentence_embedding_dimension(self):
            return self.dimension
    
    return DummyEmbedder()
```

### 4.2 FAISS向量索引详解

#### 4.2.1 索引类型选择

本系统使用`IndexFlatIP`（Inner Product）索引，适合余弦相似度搜索：

```python
def _create_new_index(self):
    """创建新的FAISS索引"""
    # 使用IndexFlatIP进行余弦相似度搜索
    # 注意：需要对向量进行L2归一化
    self.index = faiss.IndexFlatIP(self.embedding_dim)
    logger.info(f"Created new FAISS index with dimension {self.embedding_dim}")
```

**FAISS索引类型对比**：

| 索引类型 | 特点 | 适用场景 | 内存占用 | 搜索速度 |
|----------|------|----------|----------|----------|
| **IndexFlatIP** | 精确搜索，内积计算 | 小规模数据(<100K) | 高 | 中等 |
| **IndexFlatL2** | 精确搜索，L2距离 | 欧几里得距离场景 | 高 | 中等 |
| **IndexIVFFlat** | 聚类+精确搜索 | 中等规模(100K-1M) | 中等 | 快 |
| **IndexHNSW** | 图结构近似搜索 | 大规模数据(>1M) | 中等 | 很快 |

#### 4.2.2 向量归一化处理

为了使用余弦相似度，需要对所有向量进行L2归一化：

```python
async def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
    """生成并归一化嵌入向量"""
    try:
        # 批量编码
        embeddings = self.embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 10,
            batch_size=32
        )
        
        # L2归一化，使内积等价于余弦相似度
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
        return embeddings.astype(np.float32)
        
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {e}")
        raise

def _normalize_vector(self, vector: np.ndarray) -> np.ndarray:
    """向量归一化"""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm
```

#### 4.2.3 批量向量添加

```python
async def add_document(self, document_id: str, chunks: List[Dict[str, Any]]):
    """添加文档到向量存储"""
    logger.info(f"Adding document {document_id} with {len(chunks)} chunks")
    
    try:
        # 1. 提取文本内容
        texts = [chunk['content'] for chunk in chunks]
        
        # 2. 批量生成嵌入
        embeddings = await self._generate_embeddings(texts)
        
        # 3. 添加到FAISS索引
        start_idx = self.index.ntotal
        self.index.add(embeddings)
        
        # 4. 存储文档元数据
        self.documents[document_id] = {
            'id': document_id,
            'chunk_count': len(chunks),
            'start_index': start_idx,
            'end_index': start_idx + len(chunks) - 1,
            'created_at': datetime.now().isoformat()
        }
        
        # 5. 存储chunk数据
        for i, chunk in enumerate(chunks):
            chunk_index = start_idx + i
            self.chunks[chunk_index] = {
                'content': chunk['content'],
                'document_id': document_id,
                'chunk_id': chunk['id'],
                'metadata': chunk['metadata']
            }
        
        # 6. 持久化数据
        await self._save_metadata()
        
        logger.info(f"Successfully added document {document_id} to vector store")
        
    except Exception as e:
        logger.error(f"Error adding document {document_id}: {e}")
        raise
```

### 4.3 数据持久化与一致性

#### 4.3.1 文件存储结构

```
vector_db/
├── faiss.index      # FAISS索引文件（二进制）
├── metadata.json    # 文档元数据（JSON格式）
└── chunks.pkl       # chunk内容（pickle序列化）
```

#### 4.3.2 元数据管理

```python
async def _save_metadata(self):
    """保存元数据到磁盘"""
    try:
        # 保存文档元数据
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
        
        # 保存chunk数据
        with open(self.chunks_file, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        # 保存FAISS索引
        if self.index is not None:
            faiss.write_index(self.index, self.index_file)
        
        logger.debug("Metadata saved successfully")
        
    except Exception as e:
        logger.error(f"Error saving metadata: {e}")
        raise

async def _load_metadata(self):
    """从磁盘加载元数据"""
    try:
        # 加载文档元数据
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                self.documents = json.load(f)
            logger.info(f"Loaded {len(self.documents)} documents from metadata")
        else:
            self.documents = {}
            logger.info("No existing metadata found, starting fresh")
        
        # 加载chunk数据
        if os.path.exists(self.chunks_file):
            with open(self.chunks_file, 'rb') as f:
                self.chunks = pickle.load(f)
            logger.info(f"Loaded {len(self.chunks)} chunks from storage")
        else:
            self.chunks = {}
            logger.info("No existing chunks found, starting fresh")
        
        # 验证数据一致性
        await self._validate_index_consistency()
        
    except Exception as e:
        logger.error(f"Error loading metadata: {e}")
        # 如果加载失败，初始化为空
        self.documents = {}
        self.chunks = {}
```

#### 4.3.3 数据一致性验证

```python
async def _validate_index_consistency(self):
    """验证FAISS索引与chunks数据的一致性"""
    index_size = self.index.ntotal if self.index else 0
    chunks_size = len(self.chunks)
    
    logger.info(f"Validating consistency: Index size: {index_size}, Chunks size: {chunks_size}")
    
    # 检查大小一致性
    if index_size != chunks_size:
        logger.warning(f"Index-chunks size mismatch: {index_size} vs {chunks_size}")
        await self._clear_all_data()
        return
    
    # 检查索引连续性
    if chunks_size > 0:
        chunk_indices = set(self.chunks.keys())
        expected_indices = set(range(chunks_size))
        
        if chunk_indices != expected_indices:
            logger.warning("Chunk indices are not continuous")
            await self._clear_all_data()
            return
        
        # 检查索引范围
        max_index = max(chunk_indices) if chunk_indices else -1
        if max_index >= index_size:
            logger.warning(f"Chunk index {max_index} exceeds index size {index_size}")
            await self._clear_all_data()
            return
    
    logger.info("Data consistency validation passed")

async def _clear_all_data(self):
    """清除所有数据并重置"""
    logger.warning("Clearing all vector store data due to inconsistency")
    
    try:
        # 清除内存数据
        self.documents = {}
        self.chunks = {}
        
        # 重建FAISS索引
        self._create_new_index()
        
        # 删除持久化文件
        for file_path in [self.metadata_file, self.chunks_file, self.index_file]:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Removed {file_path}")
        
        logger.info("All data cleared and reset successfully")
        
    except Exception as e:
        logger.error(f"Error clearing data: {e}")
        raise
```

### 4.4 向量检索优化

#### 4.4.1 批量检索实现

```python
async def batch_search(
    self, 
    queries: List[str], 
    top_k: int = 5,
    similarity_threshold: float = None
) -> List[List[Dict[str, Any]]]:
    """批量检索，提高处理效率"""
    if similarity_threshold is None:
        similarity_threshold = settings.SIMILARITY_THRESHOLD
    
    try:
        # 1. 批量生成查询向量
        query_embeddings = await self._generate_embeddings(queries)
        
        # 2. 批量检索
        scores, indices = self.index.search(
            query_embeddings.astype(np.float32), 
            top_k * 2  # 获取更多结果用于过滤
        )
        
        # 3. 处理每个查询的结果
        all_results = []
        for i, (query_scores, query_indices) in enumerate(zip(scores, indices)):
            query_results = []
            
            for score, idx in zip(query_scores, query_indices):
                if idx == -1 or score < similarity_threshold:
                    continue
                
                if idx not in self.chunks:
                    continue
                
                chunk = self.chunks[idx]
                query_results.append({
                    'content': chunk['content'],
                    'score': float(score),
                    'document_id': chunk['document_id'],
                    'chunk_id': chunk['chunk_id'],
                    'metadata': chunk['metadata'],
                    'query_index': i
                })
                
                if len(query_results) >= top_k:
                    break
            
            all_results.append(query_results)
        
        return all_results
        
    except Exception as e:
        logger.error(f"Batch search failed: {e}")
        raise
```

#### 4.4.2 相似度计算优化

```python
def _calculate_similarity_scores(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
    """计算相似度分数"""
    # 确保向量已归一化
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    doc_norms = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    
    # 计算余弦相似度
    similarities = np.dot(doc_norms, query_norm)
    
    return similarities

def _apply_similarity_threshold(self, scores: np.ndarray, threshold: float) -> np.ndarray:
    """应用相似度阈值过滤"""
    return scores >= threshold
```

---

## 5. 检索策略与算法实现

### 5.1 当前Dense检索实现

#### 5.1.1 核心检索流程

本系统目前采用纯Dense检索策略，基于语义向量相似度进行文档检索：

```python
async def search(
    self, 
    query: str, 
    top_k: int = 5,
    similarity_threshold: float = None
) -> List[Dict[str, Any]]:
    """执行语义检索"""
    if similarity_threshold is None:
        similarity_threshold = settings.SIMILARITY_THRESHOLD
    
    logger.info(f"Searching for query: '{query}' with top_k={top_k}, threshold={similarity_threshold}")
    
    try:
        # 1. 生成查询向量
        query_embedding = await self._generate_embeddings([query])
        
        # 2. 在FAISS索引中搜索
        scores, indices = self.index.search(
            query_embedding.astype(np.float32), 
            min(top_k * 3, self.index.ntotal)  # 获取更多候选结果
        )
        
        # 3. 过滤和排序结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            # 跳过无效索引
            if idx == -1:
                continue
            
            # 应用相似度阈值
            if score < similarity_threshold:
                logger.debug(f"Skipping result with low similarity: {score}")
                continue
            
            # 检查chunk是否存在
            if idx not in self.chunks:
                logger.warning(f"Chunk index {idx} not found in chunks")
                continue
            
            chunk = self.chunks[idx]
            results.append({
                'content': chunk['content'],
                'score': float(score),
                'document_id': chunk['document_id'],
                'chunk_id': chunk['chunk_id'],
                'metadata': chunk['metadata']
            })
            
            # 达到所需数量即停止
            if len(results) >= top_k:
                break
        
        logger.info(f"Found {len(results)} relevant chunks")
        return results
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise
```

#### 5.1.2 检索性能分析

**优势**：
- **语义理解强**：能够理解查询的语义含义，找到概念相关的内容
- **跨语言支持**：支持多语言查询和文档匹配
- **实现简单**：架构清晰，易于维护和调试
- **扩展性好**：可以轻松添加新的嵌入模型

**局限性**：
- **关键词匹配弱**：对精确关键词匹配的支持不足
- **领域适应性**：通用模型在特定领域可能表现不佳
- **计算开销**：每次查询都需要生成嵌入向量
- **冷启动问题**：新领域或罕见词汇的处理能力有限

#### 5.1.3 相似度阈值优化

```python
class AdaptiveThreshold:
    """自适应相似度阈值管理"""
    
    def __init__(self, base_threshold: float = 0.3):
        self.base_threshold = base_threshold
        self.query_history = []
        self.performance_metrics = {}
    
    def calculate_threshold(self, query: str, document_count: int) -> float:
        """根据查询特征和文档数量动态调整阈值"""
        # 基础阈值
        threshold = self.base_threshold
        
        # 根据查询长度调整
        query_length = len(query.split())
        if query_length <= 2:
            threshold += 0.1  # 短查询提高阈值
        elif query_length >= 10:
            threshold -= 0.05  # 长查询降低阈值
        
        # 根据文档数量调整
        if document_count < 100:
            threshold -= 0.05  # 文档少时降低阈值
        elif document_count > 10000:
            threshold += 0.05  # 文档多时提高阈值
        
        # 根据历史性能调整
        if self._has_poor_recall_history():
            threshold -= 0.1
        
        # 确保阈值在合理范围内
        return max(0.1, min(0.8, threshold))
    
    def _has_poor_recall_history(self) -> bool:
        """检查是否有召回率不佳的历史"""
        if len(self.query_history) < 5:
            return False
        
        recent_queries = self.query_history[-5:]
        low_result_count = sum(1 for q in recent_queries if q['result_count'] < 3)
        
        return low_result_count >= 3
    
    def record_query_result(self, query: str, result_count: int, user_feedback: str = None):
        """记录查询结果用于阈值优化"""
        self.query_history.append({
            'query': query,
            'result_count': result_count,
            'timestamp': datetime.now(),
            'feedback': user_feedback
        })
        
        # 保持历史记录在合理大小
        if len(self.query_history) > 100:
            self.query_history = self.query_history[-50:]
```

### 5.2 混合检索策略设计

#### 5.2.1 BM25稀疏检索集成

虽然当前系统未实现BM25，但这里提供完整的集成方案：

```python
from rank_bm25 import BM25Okapi
import jieba  # 中文分词
from typing import List, Dict, Tuple

class HybridRetriever:
    """混合检索器：结合Dense和Sparse检索"""
    
    def __init__(self, vector_store, alpha: float = 0.7):
        self.vector_store = vector_store
        self.alpha = alpha  # Dense检索权重
        self.beta = 1 - alpha  # Sparse检索权重
        self.bm25_index = None
        self.corpus_texts = []
        self.corpus_metadata = []
    
    async def initialize_bm25(self):
        """初始化BM25索引"""
        logger.info("Initializing BM25 index...")
        
        # 获取所有文档内容
        self.corpus_texts = []
        self.corpus_metadata = []
        
        for idx, chunk in self.vector_store.chunks.items():
            # 文本预处理和分词
            processed_text = self._preprocess_text(chunk['content'])
            tokenized_text = self._tokenize_text(processed_text)
            
            self.corpus_texts.append(tokenized_text)
            self.corpus_metadata.append({
                'index': idx,
                'document_id': chunk['document_id'],
                'chunk_id': chunk['chunk_id'],
                'content': chunk['content'],
                'metadata': chunk['metadata']
            })
        
        # 构建BM25索引
        if self.corpus_texts:
            self.bm25_index = BM25Okapi(self.corpus_texts)
            logger.info(f"BM25 index built with {len(self.corpus_texts)} documents")
        else:
            logger.warning("No documents available for BM25 indexing")
    
    def _preprocess_text(self, text: str) -> str:
        """文本预处理"""
        # 转换为小写
        text = text.lower()
        
        # 移除特殊字符（保留中文、英文、数字）
        import re
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
        
        # 移除多余空格
        text = ' '.join(text.split())
        
        return text
    
    def _tokenize_text(self, text: str) -> List[str]:
        """文本分词（支持中英文）"""
        # 检测是否包含中文
        import re
        if re.search(r'[\u4e00-\u9fa5]', text):
            # 中文分词
            tokens = list(jieba.cut(text))
        else:
            # 英文分词
            tokens = text.split()
        
        # 过滤停用词和短词
        tokens = [token.strip() for token in tokens 
                 if len(token.strip()) > 1 and token.strip() not in self._get_stopwords()]
        
        return tokens
    
    def _get_stopwords(self) -> set:
        """获取停用词列表"""
        # 简化的停用词列表
        chinese_stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}
        english_stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'}
        
        return chinese_stopwords.union(english_stopwords)
    
    async def hybrid_search(
        self, 
        query: str, 
        top_k: int = 5,
        dense_top_k: int = None,
        sparse_top_k: int = None
    ) -> List[Dict[str, Any]]:
        """混合检索：结合Dense和Sparse结果"""
        if dense_top_k is None:
            dense_top_k = top_k * 2
        if sparse_top_k is None:
            sparse_top_k = top_k * 2
        
        logger.info(f"Performing hybrid search for: '{query}'")
        
        # 1. Dense检索
        dense_results = await self.vector_store.search(
            query, 
            top_k=dense_top_k,
            similarity_threshold=0.1  # 降低阈值获取更多候选
        )
        
        # 2. Sparse检索（BM25）
        sparse_results = []
        if self.bm25_index is not None:
            sparse_results = await self._bm25_search(query, sparse_top_k)
        
        # 3. 结果融合
        fused_results = self._fuse_results(dense_results, sparse_results, top_k)
        
        logger.info(f"Hybrid search returned {len(fused_results)} results")
        return fused_results
    
    async def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """BM25检索"""
        # 查询预处理和分词
        processed_query = self._preprocess_text(query)
        tokenized_query = self._tokenize_text(processed_query)
        
        if not tokenized_query:
            return []
        
        # BM25评分
        scores = self.bm25_index.get_scores(tokenized_query)
        
        # 获取top_k结果
        top_indices = scores.argsort()[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if idx < len(self.corpus_metadata) and scores[idx] > 0:
                metadata = self.corpus_metadata[idx]
                results.append({
                    'content': metadata['content'],
                    'score': float(scores[idx]),
                    'document_id': metadata['document_id'],
                    'chunk_id': metadata['chunk_id'],
                    'metadata': metadata['metadata'],
                    'retrieval_type': 'sparse'
                })
        
        return results
    
    def _fuse_results(
        self, 
        dense_results: List[Dict], 
        sparse_results: List[Dict], 
        top_k: int
    ) -> List[Dict[str, Any]]:
        """融合Dense和Sparse检索结果"""
        # 归一化分数
        dense_normalized = self._normalize_scores(dense_results, 'dense')
        sparse_normalized = self._normalize_scores(sparse_results, 'sparse')
        
        # 合并结果
        all_results = {}
        
        # 添加Dense结果
        for result in dense_normalized:
            chunk_id = result['chunk_id']
            all_results[chunk_id] = {
                **result,
                'dense_score': result['score'],
                'sparse_score': 0.0,
                'final_score': self.alpha * result['score']
            }
        
        # 添加Sparse结果
        for result in sparse_normalized:
            chunk_id = result['chunk_id']
            if chunk_id in all_results:
                # 更新现有结果
                all_results[chunk_id]['sparse_score'] = result['score']
                all_results[chunk_id]['final_score'] = (
                    self.alpha * all_results[chunk_id]['dense_score'] + 
                    self.beta * result['score']
                )
            else:
                # 添加新结果
                all_results[chunk_id] = {
                    **result,
                    'dense_score': 0.0,
                    'sparse_score': result['score'],
                    'final_score': self.beta * result['score']
                }
        
        # 按最终分数排序
        sorted_results = sorted(
            all_results.values(), 
            key=lambda x: x['final_score'], 
            reverse=True
        )
        
        # 返回top_k结果
        final_results = []
        for result in sorted_results[:top_k]:
            final_results.append({
                'content': result['content'],
                'score': result['final_score'],
                'document_id': result['document_id'],
                'chunk_id': result['chunk_id'],
                'metadata': result['metadata'],
                'dense_score': result['dense_score'],
                'sparse_score': result['sparse_score'],
                'retrieval_method': 'hybrid'
            })
        
        return final_results
    
    def _normalize_scores(self, results: List[Dict], method: str) -> List[Dict]:
        """归一化检索分数"""
        if not results:
            return results
        
        scores = [r['score'] for r in results]
        
        if method == 'dense':
            # Dense分数通常在[0,1]范围内，使用min-max归一化
            min_score = min(scores)
            max_score = max(scores)
            if max_score > min_score:
                for i, result in enumerate(results):
                    result['score'] = (scores[i] - min_score) / (max_score - min_score)
        
        elif method == 'sparse':
            # BM25分数使用对数归一化
            import math
            max_score = max(scores)
            if max_score > 0:
                for i, result in enumerate(results):
                    result['score'] = math.log(1 + scores[i]) / math.log(1 + max_score)
        
        return results
```

#### 5.2.2 重排序（Rerank）机制

```python
from sentence_transformers import CrossEncoder

class RerankerService:
    """重排序服务"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.reranker = None
        self.initialized = False
    
    async def initialize(self):
        """初始化重排序模型"""
        try:
            self.reranker = CrossEncoder(self.model_name)
            self.initialized = True
            logger.info(f"Reranker initialized: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to initialize reranker: {e}")
            self.initialized = False
    
    async def rerank(
        self, 
        query: str, 
        candidates: List[Dict[str, Any]], 
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """对候选结果进行重排序"""
        if not self.initialized or not candidates:
            return candidates
        
        if top_k is None:
            top_k = len(candidates)
        
        logger.info(f"Reranking {len(candidates)} candidates")
        
        try:
            # 准备查询-文档对
            query_doc_pairs = [
                [query, candidate['content']] 
                for candidate in candidates
            ]
            
            # 计算重排序分数
            rerank_scores = self.reranker.predict(query_doc_pairs)
            
            # 更新候选结果
            for i, candidate in enumerate(candidates):
                candidate['rerank_score'] = float(rerank_scores[i])
                candidate['original_score'] = candidate['score']
                candidate['score'] = float(rerank_scores[i])
            
            # 按重排序分数排序
            reranked_results = sorted(
                candidates, 
                key=lambda x: x['rerank_score'], 
                reverse=True
            )
            
            logger.info(f"Reranking completed, returning top {top_k} results")
            return reranked_results[:top_k]
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return candidates
    
    def calculate_score_improvement(self, original_results: List[Dict], reranked_results: List[Dict]) -> Dict:
        """计算重排序效果"""
        if len(original_results) != len(reranked_results):
            return {}
        
        # 计算排序变化
        position_changes = []
        for i, reranked in enumerate(reranked_results):
            original_pos = next(
                (j for j, orig in enumerate(original_results) 
                 if orig['chunk_id'] == reranked['chunk_id']), 
                -1
            )
            if original_pos != -1:
                position_changes.append(abs(i - original_pos))
        
        return {
            'avg_position_change': sum(position_changes) / len(position_changes) if position_changes else 0,
            'max_position_change': max(position_changes) if position_changes else 0,
            'reranked_count': len(reranked_results)
        }
```

---

## 6. 生成模型与Prompt工程

### 6.1 Ollama集成架构

#### 6.1.1 Ollama客户端设计

本系统通过HTTP API与Ollama服务进行交互，支持多种大语言模型：

```python
import aiohttp
import asyncio
import json
from typing import Dict, Any, AsyncGenerator, Optional

class OllamaClient:
    """Ollama API客户端"""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip('/')
        self.session = None
        self.available_models = []
        self.current_model = None
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=300),  # 5分钟超时
            connector=aiohttp.TCPConnector(limit=10)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        if self.session:
            await self.session.close()
    
    async def test_connection(self) -> bool:
        """测试Ollama服务连接"""
        try:
            async with self.session.get(f"{self.base_url}/api/tags") as response:
                if response.status == 200:
                    data = await response.json()
                    self.available_models = [model['name'] for model in data.get('models', [])]
                    logger.info(f"Connected to Ollama. Available models: {self.available_models}")
                    return True
                else:
                    logger.error(f"Ollama connection failed with status: {response.status}")
                    return False
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            return False
    
    def set_model(self, model_name: str):
        """设置当前使用的模型"""
        if model_name in self.available_models:
            self.current_model = model_name
            logger.info(f"Model set to: {model_name}")
        else:
            logger.warning(f"Model {model_name} not available. Available: {self.available_models}")
            # 使用第一个可用模型作为默认
            if self.available_models:
                self.current_model = self.available_models[0]
                logger.info(f"Using default model: {self.current_model}")
```

#### 6.1.2 模型配置与参数优化

```python
class ModelConfig:
    """模型配置管理"""
    
    def __init__(self):
        self.configs = {
            'llama2': {
                'temperature': 0.1,
                'top_p': 0.9,
                'top_k': 40,
                'num_predict': 2048,
                'repeat_penalty': 1.1,
                'context_length': 4096
            },
            'llama3': {
                'temperature': 0.1,
                'top_p': 0.9,
                'top_k': 40,
                'num_predict': 2048,
                'repeat_penalty': 1.05,
                'context_length': 8192
            },
            'mistral': {
                'temperature': 0.2,
                'top_p': 0.95,
                'top_k': 50,
                'num_predict': 1024,
                'repeat_penalty': 1.1,
                'context_length': 4096
            },
            'qwen': {
                'temperature': 0.1,
                'top_p': 0.8,
                'top_k': 30,
                'num_predict': 2048,
                'repeat_penalty': 1.05,
                'context_length': 8192
            }
        }
    
    def get_config(self, model_name: str) -> Dict[str, Any]:
        """获取模型配置"""
        # 根据模型名称匹配配置
        for key, config in self.configs.items():
            if key.lower() in model_name.lower():
                return config.copy()
        
        # 默认配置
        return self.configs['llama2'].copy()
    
    def optimize_for_task(self, config: Dict[str, Any], task_type: str) -> Dict[str, Any]:
        """根据任务类型优化配置"""
        if task_type == 'qa':
            # 问答任务：降低温度，提高确定性
            config['temperature'] = max(0.05, config['temperature'] - 0.05)
            config['top_p'] = min(0.85, config['top_p'] - 0.05)
        
        elif task_type == 'summarization':
            # 摘要任务：适中的创造性
            config['temperature'] = 0.15
            config['top_p'] = 0.9
        
        elif task_type == 'creative':
            # 创造性任务：提高温度
            config['temperature'] = min(0.8, config['temperature'] + 0.2)
            config['top_p'] = min(0.95, config['top_p'] + 0.05)
        
        return config
```

### 6.2 Prompt工程详解

#### 6.2.1 核心Prompt模板设计

系统采用结构化的Prompt模板，确保生成质量和一致性：

```python
class PromptTemplate:
    """Prompt模板管理器"""
    
    def __init__(self):
        self.base_template = """
你是一个专业的文档问答助手。请根据提供的文档内容回答用户的问题。

**重要指导原则**：
1. 仅基于提供的文档内容进行回答
2. 如果文档中没有相关信息，请明确说明
3. 回答要准确、详细，并使用Markdown格式
4. 可以引用文档中的具体内容来支持你的回答
5. 保持客观中立的语调

**文档内容**：
{context}

**用户问题**：
{question}

**回答**：
"""
        
        self.specialized_templates = {
            'technical': """
你是一个技术文档专家。请基于提供的技术文档内容，为用户提供准确的技术解答。

**技术回答要求**：
1. 提供准确的技术信息和步骤
2. 包含相关的代码示例（如果文档中有）
3. 解释技术概念和原理
4. 指出可能的注意事项或限制
5. 使用专业但易懂的语言

**技术文档内容**：
{context}

**技术问题**：
{question}

**技术解答**：
""",
            
            'business': """
你是一个商业文档分析师。请基于提供的商业文档内容，为用户提供专业的商业分析和建议。

**商业分析要求**：
1. 提供基于数据的客观分析
2. 识别关键的商业指标和趋势
3. 给出实用的商业建议
4. 考虑风险和机会
5. 使用清晰的商业语言

**商业文档内容**：
{context}

**商业问题**：
{question}

**商业分析**：
""",
            
            'academic': """
你是一个学术研究助手。请基于提供的学术文献内容，为用户提供严谨的学术解答。

**学术回答要求**：
1. 保持学术严谨性和客观性
2. 引用具体的研究发现和数据
3. 讨论相关的理论框架
4. 指出研究的局限性
5. 使用学术规范的语言

**学术文献内容**：
{context}

**学术问题**：
{question}

**学术解答**：
"""
        }
    
    def create_prompt(
        self, 
        context: str, 
        question: str, 
        template_type: str = 'base',
        custom_instructions: str = None
    ) -> str:
        """创建完整的prompt"""
        
        # 选择模板
        if template_type == 'base':
            template = self.base_template
        elif template_type in self.specialized_templates:
            template = self.specialized_templates[template_type]
        else:
            logger.warning(f"Unknown template type: {template_type}, using base template")
            template = self.base_template
        
        # 处理上下文
        processed_context = self._process_context(context)
        
        # 处理问题
        processed_question = self._process_question(question)
        
        # 生成prompt
        prompt = template.format(
            context=processed_context,
            question=processed_question
        )
        
        # 添加自定义指令
        if custom_instructions:
            prompt += f"\n\n**额外指令**：\n{custom_instructions}\n"
        
        return prompt
    
    def _process_context(self, context: str) -> str:
        """处理上下文内容"""
        if not context.strip():
            return "[没有找到相关文档内容]"
        
        # 限制上下文长度
        max_context_length = 8000  # 字符数限制
        if len(context) > max_context_length:
            # 智能截断：保留开头和结尾
            half_length = max_context_length // 2 - 50
            truncated_context = (
                context[:half_length] + 
                "\n\n[... 内容过长，已截断 ...]\n\n" + 
                context[-half_length:]
            )
            logger.info(f"Context truncated from {len(context)} to {len(truncated_context)} characters")
            return truncated_context
        
        return context
    
    def _process_question(self, question: str) -> str:
        """处理用户问题"""
        # 清理问题格式
        question = question.strip()
        
        # 确保问题以问号结尾（如果是疑问句）
        if self._is_question(question) and not question.endswith('?'):
            question += '?'
        
        return question
    
    def _is_question(self, text: str) -> bool:
        """判断是否为疑问句"""
        question_words = ['什么', '怎么', '如何', '为什么', '哪里', '谁', '何时', '多少', 
                         'what', 'how', 'why', 'where', 'who', 'when', 'which']
        
        text_lower = text.lower()
        return any(word in text_lower for word in question_words)
```

#### 6.2.2 上下文优化策略

```python
class ContextOptimizer:
    """上下文优化器"""
    
    def __init__(self):
        self.max_context_tokens = 6000  # 估算的token限制
        self.chunk_separator = "\n\n---\n\n"
    
    def optimize_context(
        self, 
        chunks: List[Dict[str, Any]], 
        query: str,
        max_chunks: int = 5
    ) -> str:
        """优化检索到的chunks为最佳上下文"""
        
        if not chunks:
            return ""
        
        # 1. 按相关性排序（已经排序）
        sorted_chunks = chunks[:max_chunks]
        
        # 2. 去重相似内容
        deduplicated_chunks = self._deduplicate_chunks(sorted_chunks)
        
        # 3. 重新排序以提高连贯性
        reordered_chunks = self._reorder_for_coherence(deduplicated_chunks)
        
        # 4. 构建最终上下文
        context_parts = []
        total_length = 0
        
        for i, chunk in enumerate(reordered_chunks):
            chunk_text = self._format_chunk(chunk, i + 1)
            
            # 检查长度限制
            if total_length + len(chunk_text) > self.max_context_tokens * 4:  # 粗略估算
                logger.info(f"Context length limit reached, using {i} chunks")
                break
            
            context_parts.append(chunk_text)
            total_length += len(chunk_text)
        
        return self.chunk_separator.join(context_parts)
    
    def _deduplicate_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """去除重复或高度相似的chunks"""
        if len(chunks) <= 1:
            return chunks
        
        deduplicated = [chunks[0]]  # 保留第一个（最相关的）
        
        for chunk in chunks[1:]:
            is_duplicate = False
            
            for existing in deduplicated:
                similarity = self._calculate_text_similarity(
                    chunk['content'], 
                    existing['content']
                )
                
                if similarity > 0.8:  # 80%相似度阈值
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                deduplicated.append(chunk)
        
        logger.info(f"Deduplicated chunks: {len(chunks)} -> {len(deduplicated)}")
        return deduplicated
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似度（简化版）"""
        # 使用Jaccard相似度
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        if not union:
            return 0.0
        
        return len(intersection) / len(union)
    
    def _reorder_for_coherence(self, chunks: List[Dict]) -> List[Dict]:
        """重新排序chunks以提高连贯性"""
        if len(chunks) <= 2:
            return chunks
        
        # 简单策略：按文档ID和chunk位置排序
        def sort_key(chunk):
            doc_id = chunk.get('document_id', '')
            chunk_metadata = chunk.get('metadata', {})
            chunk_index = chunk_metadata.get('chunk_index', 0)
            return (doc_id, chunk_index)
        
        # 保持第一个chunk（最相关）在前面
        first_chunk = chunks[0]
        remaining_chunks = sorted(chunks[1:], key=sort_key)
        
        return [first_chunk] + remaining_chunks
    
    def _format_chunk(self, chunk: Dict, index: int) -> str:
        """格式化单个chunk"""
        content = chunk['content'].strip()
        doc_id = chunk.get('document_id', 'Unknown')
        score = chunk.get('score', 0.0)
        
        # 添加来源信息
        header = f"**文档片段 {index}** (来源: {doc_id}, 相关度: {score:.3f})"
        
        return f"{header}\n{content}"
```

### 6.3 流式响应实现

#### 6.3.1 异步流式生成

```python
async def stream_query(
    self, 
    prompt: str, 
    model: str = None,
    config: Dict[str, Any] = None
) -> AsyncGenerator[str, None]:
    """流式查询Ollama API"""
    if model is None:
        model = self.current_model
    
    if not model:
        raise ValueError("No model specified and no default model set")
    
    # 获取模型配置
    if config is None:
        model_config = ModelConfig()
        config = model_config.get_config(model)
        config = model_config.optimize_for_task(config, 'qa')
    
    # 构建请求数据
    data = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": config.get('temperature', 0.1),
            "top_p": config.get('top_p', 0.9),
            "top_k": config.get('top_k', 40),
            "num_predict": config.get('num_predict', 2048),
            "repeat_penalty": config.get('repeat_penalty', 1.1)
        }
    }
    
    logger.info(f"Starting stream query with model: {model}")
    
    try:
        async with self.session.post(
            f"{self.base_url}/api/generate",
            json=data,
            headers={'Content-Type': 'application/json'}
        ) as response:
            
            if response.status != 200:
                error_text = await response.text()
                raise Exception(f"Ollama API error {response.status}: {error_text}")
            
            # 流式读取响应
            buffer = ""
            async for chunk in response.content.iter_chunked(1024):
                buffer += chunk.decode('utf-8')
                
                # 处理完整的JSON行
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    line = line.strip()
                    
                    if line:
                        try:
                            data = json.loads(line)
                            
                            # 检查是否完成
                            if data.get('done', False):
                                logger.info("Stream completed")
                                return
                            
                            # 提取响应文本
                            response_text = data.get('response', '')
                            if response_text:
                                yield response_text
                                
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse JSON line: {line}, error: {e}")
                            continue
            
            # 处理剩余的buffer
            if buffer.strip():
                try:
                    data = json.loads(buffer.strip())
                    response_text = data.get('response', '')
                    if response_text:
                        yield response_text
                except json.JSONDecodeError:
                    pass
                    
    except Exception as e:
        logger.error(f"Stream query failed: {e}")
        raise
```

#### 6.3.2 流式响应优化

```python
class StreamProcessor:
    """流式响应处理器"""
    
    def __init__(self):
        self.buffer_size = 50  # 字符缓冲大小
        self.sentence_endings = {'.', '!', '?', '。', '！', '？'}
        self.paragraph_markers = {'\n\n', '\n\n\n'}
    
    async def process_stream(
        self, 
        stream: AsyncGenerator[str, None],
        enable_buffering: bool = True
    ) -> AsyncGenerator[str, None]:
        """处理流式响应，优化输出体验"""
        
        if not enable_buffering:
            # 直接转发
            async for chunk in stream:
                yield chunk
            return
        
        buffer = ""
        sentence_buffer = ""
        
        async for chunk in stream:
            buffer += chunk
            sentence_buffer += chunk
            
            # 检查是否有完整的句子
            if any(ending in sentence_buffer for ending in self.sentence_endings):
                # 找到句子结束位置
                for i, char in enumerate(sentence_buffer):
                    if char in self.sentence_endings:
                        # 输出到句子结束
                        complete_sentence = sentence_buffer[:i+1]
                        yield complete_sentence
                        
                        # 更新缓冲区
                        sentence_buffer = sentence_buffer[i+1:]
                        break
            
            # 检查段落分隔
            elif any(marker in buffer for marker in self.paragraph_markers):
                # 输出段落
                for marker in self.paragraph_markers:
                    if marker in buffer:
                        parts = buffer.split(marker, 1)
                        yield parts[0] + marker
                        buffer = parts[1] if len(parts) > 1 else ""
                        sentence_buffer = buffer
                        break
            
            # 缓冲区满时强制输出
            elif len(buffer) >= self.buffer_size:
                # 寻找合适的断点（空格、标点等）
                break_point = self._find_break_point(buffer)
                
                if break_point > 0:
                    yield buffer[:break_point]
                    buffer = buffer[break_point:]
                    sentence_buffer = buffer
                else:
                    # 没有合适断点，直接输出一半
                    mid_point = len(buffer) // 2
                    yield buffer[:mid_point]
                    buffer = buffer[mid_point:]
                    sentence_buffer = buffer
        
        # 输出剩余内容
        if buffer:
            yield buffer
    
    def _find_break_point(self, text: str) -> int:
        """寻找合适的文本断点"""
        # 优先在空格处断开
        for i in range(len(text) - 1, 0, -1):
            if text[i] == ' ':
                return i + 1
        
        # 其次在标点处断开
        for i in range(len(text) - 1, 0, -1):
            if text[i] in '，,；;：:':
                return i + 1
        
        return 0
```

---

## 7. 系统集成与API设计

### 7.1 FastAPI后端架构

#### 7.1.1 应用程序结构设计

本系统采用FastAPI构建RESTful API，提供文档管理和查询服务：

```python
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
import uvicorn

# 全局变量
vector_store = None
ollama_client = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用程序生命周期管理"""
    global vector_store, ollama_client
    
    # 启动时初始化
    logger.info("Initializing application...")
    
    try:
        # 初始化向量存储
        vector_store = VectorStore()
        await vector_store.initialize()
        logger.info("Vector store initialized")
        
        # 初始化Ollama客户端
        ollama_client = OllamaClient(settings.OLLAMA_BASE_URL)
        async with ollama_client:
            connection_ok = await ollama_client.test_connection()
            if connection_ok:
                ollama_client.set_model(settings.OLLAMA_MODEL)
                logger.info("Ollama client initialized")
            else:
                logger.warning("Ollama connection failed, some features may not work")
        
        logger.info("Application startup completed")
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        raise
    
    yield
    
    # 关闭时清理
    logger.info("Shutting down application...")
    if ollama_client and ollama_client.session:
        await ollama_client.session.close()
    logger.info("Application shutdown completed")

# 创建FastAPI应用
app = FastAPI(
    title="dotOCR RAG API",
    description="基于OCR和RAG技术的文档问答系统",
    version="1.0.0",
    lifespan=lifespan
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

#### 7.1.2 API端点设计

**文档管理API**：

```python
from pydantic import BaseModel
from typing import List, Optional
import uuid
from datetime import datetime

# 请求/响应模型
class DocumentInfo(BaseModel):
    id: str
    filename: str
    upload_time: datetime
    chunk_count: int
    file_size: int
    status: str

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 5
    similarity_threshold: Optional[float] = None
    stream: Optional[bool] = False

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    processing_time: float
    model_used: str

@app.post("/upload", response_model=Dict[str, str])
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """上传并处理文档"""
    
    # 验证文件类型
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=400, 
            detail="Only PDF files are supported"
        )
    
    # 生成文档ID
    document_id = str(uuid.uuid4())
    
    try:
        # 保存上传文件
        file_path = os.path.join(settings.UPLOAD_DIR, f"{document_id}_{file.filename}")
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # 后台处理文档
        background_tasks.add_task(
            process_document_background, 
            document_id, 
            file_path, 
            file.filename
        )
        
        logger.info(f"Document uploaded: {document_id} - {file.filename}")
        
        return {
            "document_id": document_id,
            "filename": file.filename,
            "status": "processing",
            "message": "Document uploaded successfully and is being processed"
        }
        
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

async def process_document_background(
    document_id: str, 
    file_path: str, 
    filename: str
):
    """后台处理文档"""
    try:
        logger.info(f"Starting background processing for {document_id}")
        
        # 初始化PDF处理器
        pdf_processor = PDFProcessor()
        
        # 提取文本
        text_content = await pdf_processor.extract_text(file_path)
        
        if not text_content.strip():
            logger.error(f"No text extracted from {filename}")
            return
        
        # 创建文档块
        chunks = pdf_processor.create_chunks(text_content, document_id)
        
        # 添加到向量存储
        await vector_store.add_document(document_id, chunks)
        
        # 获取文档信息
        doc_info = pdf_processor.get_document_info(file_path, len(chunks))
        
        logger.info(f"Document processed successfully: {document_id} - {len(chunks)} chunks")
        
    except Exception as e:
        logger.error(f"Background processing failed for {document_id}: {e}")
    
    finally:
        # 清理临时文件
        if os.path.exists(file_path):
            os.remove(file_path)

@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents():
    """获取文档列表"""
    try:
        stats = await vector_store.get_stats()
        documents = []
        
        for doc_id, doc_data in stats.get('documents', {}).items():
            documents.append(DocumentInfo(
                id=doc_id,
                filename=doc_data.get('filename', 'Unknown'),
                upload_time=datetime.fromisoformat(doc_data.get('created_at', datetime.now().isoformat())),
                chunk_count=doc_data.get('chunk_count', 0),
                file_size=doc_data.get('file_size', 0),
                status='processed'
            ))
        
        return documents
        
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve documents")

@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """删除文档"""
    try:
        success = await vector_store.delete_document(document_id)
        
        if success:
            logger.info(f"Document deleted: {document_id}")
            return {"message": "Document deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
            
    except Exception as e:
        logger.error(f"Failed to delete document {document_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete document")
```

**查询API**：

```python
@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """查询文档（非流式）"""
    start_time = time.time()
    
    try:
        # 检索相关文档
        search_results = await vector_store.search(
            request.question,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold
        )
        
        if not search_results:
            return QueryResponse(
                answer="抱歉，我没有找到与您的问题相关的文档内容。",
                sources=[],
                processing_time=time.time() - start_time,
                model_used=ollama_client.current_model or "unknown"
            )
        
        # 构建上下文
        context = "\n\n".join([
            f"文档片段 {i+1}:\n{result['content']}"
            for i, result in enumerate(search_results)
        ])
        
        # 生成回答
        prompt = ollama_client._create_prompt(context, request.question)
        
        async with ollama_client:
            answer = await ollama_client.query(prompt)
        
        # 处理来源信息
        sources = [
            {
                "content": result['content'][:200] + "..." if len(result['content']) > 200 else result['content'],
                "document_id": result['document_id'],
                "score": result['score'],
                "metadata": result['metadata']
            }
            for result in search_results
        ]
        
        processing_time = time.time() - start_time
        
        logger.info(f"Query processed in {processing_time:.2f}s: '{request.question[:50]}...'")
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            processing_time=processing_time,
            model_used=ollama_client.current_model or "unknown"
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@app.post("/query/stream")
async def stream_query_documents(request: QueryRequest):
    """流式查询文档"""
    
    async def generate_response():
        try:
            # 检索相关文档
            search_results = await vector_store.search(
                request.question,
                top_k=request.top_k,
                similarity_threshold=request.similarity_threshold
            )
            
            if not search_results:
                yield "data: {\"type\": \"error\", \"content\": \"没有找到相关文档内容\"}\n\n"
                return
            
            # 发送来源信息
            sources_data = {
                "type": "sources",
                "content": [
                    {
                        "document_id": result['document_id'],
                        "score": result['score'],
                        "preview": result['content'][:100] + "..." if len(result['content']) > 100 else result['content']
                    }
                    for result in search_results
                ]
            }
            yield f"data: {json.dumps(sources_data, ensure_ascii=False)}\n\n"
            
            # 构建上下文和prompt
            context = "\n\n".join([
                f"文档片段 {i+1}:\n{result['content']}"
                for i, result in enumerate(search_results)
            ])
            
            prompt = ollama_client._create_prompt(context, request.question)
            
            # 流式生成回答
            async with ollama_client:
                async for chunk in ollama_client.stream_query(prompt):
                    chunk_data = {
                        "type": "content",
                        "content": chunk
                    }
                    yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"
            
            # 发送完成信号
            yield "data: {\"type\": \"done\"}\n\n"
            
        except Exception as e:
            logger.error(f"Stream query failed: {e}")
            error_data = {
                "type": "error",
                "content": f"查询处理失败: {str(e)}"
            }
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate_response(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )
```

#### 7.1.3 错误处理与监控

```python
from fastapi import Request
from fastapi.responses import JSONResponse
import traceback

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理器"""
    logger.error(f"Unhandled exception: {exc}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": "An unexpected error occurred",
            "request_id": str(uuid.uuid4())
        }
    )

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """请求日志中间件"""
    start_time = time.time()
    
    # 记录请求
    logger.info(f"Request: {request.method} {request.url}")
    
    # 处理请求
    response = await call_next(request)
    
    # 记录响应
    process_time = time.time() - start_time
    logger.info(f"Response: {response.status_code} - {process_time:.3f}s")
    
    # 添加响应头
    response.headers["X-Process-Time"] = str(process_time)
    
    return response

@app.get("/health")
async def health_check():
    """健康检查端点"""
    try:
        # 检查向量存储
        vector_stats = await vector_store.get_stats()
        
        # 检查Ollama连接
        ollama_status = "unknown"
        if ollama_client:
            async with ollama_client:
                ollama_status = "connected" if await ollama_client.test_connection() else "disconnected"
        
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "vector_store": {
                    "status": "healthy",
                    "documents": len(vector_stats.get('documents', {})),
                    "total_chunks": vector_stats.get('total_chunks', 0)
                },
                "ollama": {
                    "status": ollama_status,
                    "model": ollama_client.current_model if ollama_client else None
                }
            }
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
        )

@app.get("/stats")
async def get_system_stats():
    """获取系统统计信息"""
    try:
        vector_stats = await vector_store.get_stats()
        
        return {
            "vector_store": vector_stats,
            "system": {
                "uptime": time.time() - start_time,
                "memory_usage": psutil.Process().memory_info().rss / 1024 / 1024,  # MB
                "cpu_percent": psutil.cpu_percent()
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve statistics")
```

### 7.2 前端集成架构

#### 7.2.1 Streamlit应用设计

```python
import streamlit as st
import requests
import json
from typing import Dict, List
import time

# 页面配置
st.set_page_config(
    page_title="dotOCR RAG 文档问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 全局配置
API_BASE_URL = "http://localhost:8000"

class APIClient:
    """API客户端封装"""
    
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
    
    def upload_document(self, file) -> Dict:
        """上传文档"""
        files = {'file': (file.name, file, 'application/pdf')}
        response = self.session.post(f"{self.base_url}/upload", files=files)
        response.raise_for_status()
        return response.json()
    
    def list_documents(self) -> List[Dict]:
        """获取文档列表"""
        response = self.session.get(f"{self.base_url}/documents")
        response.raise_for_status()
        return response.json()
    
    def delete_document(self, document_id: str) -> Dict:
        """删除文档"""
        response = self.session.delete(f"{self.base_url}/documents/{document_id}")
        response.raise_for_status()
        return response.json()
    
    def query_documents(self, question: str, **kwargs) -> Dict:
        """查询文档"""
        data = {'question': question, **kwargs}
        response = self.session.post(f"{self.base_url}/query", json=data)
        response.raise_for_status()
        return response.json()
    
    def stream_query(self, question: str, **kwargs):
        """流式查询"""
        data = {'question': question, **kwargs}
        response = self.session.post(
            f"{self.base_url}/query/stream", 
            json=data, 
            stream=True
        )
        response.raise_for_status()
        
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    try:
                        data = json.loads(line[6:])
                        yield data
                    except json.JSONDecodeError:
                        continue
    
    def get_health(self) -> Dict:
        """健康检查"""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

# 初始化API客户端
api_client = APIClient(API_BASE_URL)

def main():
    """主应用程序"""
    st.title("📚 dotOCR RAG 文档问答系统")
    st.markdown("基于OCR和RAG技术的智能文档问答平台")
    
    # 侧边栏
    with st.sidebar:
        st.header("系统控制")
        
        # 健康检查
        if st.button("🔍 系统状态检查"):
            check_system_health()
        
        st.divider()
        
        # 文档管理
        st.header("📄 文档管理")
        
        # 文档上传
        uploaded_file = st.file_uploader(
            "上传PDF文档",
            type=['pdf'],
            help="支持PDF格式文档，文件大小限制50MB"
        )
        
        if uploaded_file is not None:
            if st.button("📤 上传文档"):
                upload_document(uploaded_file)
        
        st.divider()
        
        # 文档列表
        if st.button("📋 刷新文档列表"):
            st.rerun()
        
        display_document_list()
    
    # 主内容区域
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 智能问答")
        
        # 查询界面
        question = st.text_area(
            "请输入您的问题：",
            height=100,
            placeholder="例如：这个文档的主要内容是什么？"
        )
        
        # 查询参数
        with st.expander("🔧 高级设置"):
            col_a, col_b = st.columns(2)
            with col_a:
                top_k = st.slider("返回结果数量", 1, 10, 5)
                similarity_threshold = st.slider("相似度阈值", 0.0, 1.0, 0.3, 0.1)
            with col_b:
                enable_stream = st.checkbox("启用流式响应", value=True)
                show_sources = st.checkbox("显示来源信息", value=True)
        
        # 查询按钮
        if st.button("🚀 开始查询", type="primary"):
            if question.strip():
                if enable_stream:
                    handle_stream_query(question, top_k, similarity_threshold, show_sources)
                else:
                    handle_normal_query(question, top_k, similarity_threshold, show_sources)
            else:
                st.warning("请输入问题后再查询")
    
    with col2:
        st.header("📊 系统信息")
        display_system_info()

def check_system_health():
    """检查系统健康状态"""
    try:
        with st.spinner("检查系统状态..."):
            health_data = api_client.get_health()
        
        if health_data['status'] == 'healthy':
            st.success("✅ 系统运行正常")
            
            # 显示服务状态
            services = health_data.get('services', {})
            
            st.write("**服务状态：**")
            for service_name, service_info in services.items():
                status = service_info.get('status', 'unknown')
                if status == 'healthy' or status == 'connected':
                    st.write(f"- {service_name}: ✅ {status}")
                else:
                    st.write(f"- {service_name}: ❌ {status}")
        else:
            st.error("❌ 系统状态异常")
            
    except Exception as e:
        st.error(f"❌ 无法连接到后端服务: {str(e)}")

def upload_document(uploaded_file):
    """上传文档"""
    try:
        with st.spinner(f"正在上传 {uploaded_file.name}..."):
            result = api_client.upload_document(uploaded_file)
        
        st.success(f"✅ 文档上传成功！文档ID: {result['document_id']}")
        st.info("📝 文档正在后台处理中，请稍后查询")
        
        # 自动刷新文档列表
        time.sleep(1)
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ 上传失败: {str(e)}")

def display_document_list():
    """显示文档列表"""
    try:
        documents = api_client.list_documents()
        
        if documents:
            st.write(f"**已上传文档 ({len(documents)}个)：**")
            
            for doc in documents:
                with st.container():
                    col_a, col_b = st.columns([3, 1])
                    
                    with col_a:
                        st.write(f"📄 {doc['filename']}")
                        st.caption(f"块数: {doc['chunk_count']} | 状态: {doc['status']}")
                    
                    with col_b:
                        if st.button("🗑️", key=f"delete_{doc['id']}", help="删除文档"):
                            delete_document(doc['id'], doc['filename'])
        else:
            st.info("📝 暂无已上传的文档")
            
    except Exception as e:
        st.error(f"❌ 获取文档列表失败: {str(e)}")

def delete_document(document_id: str, filename: str):
    """删除文档"""
    try:
        with st.spinner(f"正在删除 {filename}..."):
            api_client.delete_document(document_id)
        
        st.success(f"✅ 文档 {filename} 删除成功")
        time.sleep(1)
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ 删除失败: {str(e)}")

def handle_normal_query(question: str, top_k: int, similarity_threshold: float, show_sources: bool):
    """处理普通查询"""
    try:
        with st.spinner("正在查询..."):
            result = api_client.query_documents(
                question=question,
                top_k=top_k,
                similarity_threshold=similarity_threshold
            )
        
        # 显示回答
        st.subheader("🤖 AI回答")
        st.markdown(result['answer'])
        
        # 显示处理信息
        st.caption(f"处理时间: {result['processing_time']:.2f}秒 | 模型: {result['model_used']}")
        
        # 显示来源
        if show_sources and result['sources']:
            st.subheader("📚 参考来源")
            for i, source in enumerate(result['sources'], 1):
                with st.expander(f"来源 {i} (相关度: {source['score']:.3f})"):
                    st.write(source['content'])
                    st.caption(f"文档ID: {source['document_id']}")
        
    except Exception as e:
        st.error(f"❌ 查询失败: {str(e)}")

def handle_stream_query(question: str, top_k: int, similarity_threshold: float, show_sources: bool):
    """处理流式查询"""
    try:
        # 创建占位符
        answer_placeholder = st.empty()
        sources_placeholder = st.empty()
        
        answer_text = ""
        sources_data = []
        
        # 流式处理
        for chunk in api_client.stream_query(
            question=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold
        ):
            chunk_type = chunk.get('type')
            
            if chunk_type == 'content':
                answer_text += chunk.get('content', '')
                answer_placeholder.markdown(f"🤖 **AI回答**\n\n{answer_text}")
            
            elif chunk_type == 'sources':
                sources_data = chunk.get('content', [])
            
            elif chunk_type == 'error':
                st.error(f"❌ {chunk.get('content', '查询出错')}")
                return
            
            elif chunk_type == 'done':
                break
        
        # 显示最终结果
        if answer_text:
            answer_placeholder.markdown(f"🤖 **AI回答**\n\n{answer_text}")
        
        # 显示来源
        if show_sources and sources_data:
            with sources_placeholder.container():
                st.subheader("📚 参考来源")
                for i, source in enumerate(sources_data, 1):
                    with st.expander(f"来源 {i} (相关度: {source['score']:.3f})"):
                        st.write(source['preview'])
                        st.caption(f"文档ID: {source['document_id']}")
        
    except Exception as e:
        st.error(f"❌ 流式查询失败: {str(e)}")

def display_system_info():
    """显示系统信息"""
    try:
        health_data = api_client.get_health()
        
        if health_data['status'] == 'healthy':
            services = health_data.get('services', {})
            
            # 向量存储信息
            vector_info = services.get('vector_store', {})
            st.metric("📄 文档数量", vector_info.get('documents', 0))
            st.metric("📝 文档块数量", vector_info.get('total_chunks', 0))
            
            # Ollama信息
            ollama_info = services.get('ollama', {})
            st.write(f"**🤖 AI模型**: {ollama_info.get('model', 'Unknown')}")
            st.write(f"**🔗 连接状态**: {ollama_info.get('status', 'Unknown')}")
        
    except Exception as e:
        st.warning("无法获取系统信息")

if __name__ == "__main__":
    main()
```

---

## 8. 性能优化与监控

### 8.1 缓存机制设计

#### 8.1.1 多层缓存架构

为了提升系统响应速度，本系统实现了多层缓存机制：

```python
import redis
import pickle
import hashlib
from typing import Optional, Any, Dict, List
from functools import wraps
import asyncio
from datetime import datetime, timedelta

class CacheManager:
    """缓存管理器"""
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_client = redis.from_url(redis_url, decode_responses=False)
        self.local_cache = {}  # 内存缓存
        self.cache_stats = {
            'hits': 0,
            'misses': 0,
            'local_hits': 0,
            'redis_hits': 0
        }
    
    def _generate_cache_key(self, prefix: str, *args, **kwargs) -> str:
        """生成缓存键"""
        # 创建唯一标识符
        content = f"{prefix}:{args}:{sorted(kwargs.items())}"
        return f"rag_cache:{hashlib.md5(content.encode()).hexdigest()}"
    
    async def get(self, key: str) -> Optional[Any]:
        """获取缓存值"""
        # 1. 检查本地缓存
        if key in self.local_cache:
            cache_item = self.local_cache[key]
            if cache_item['expires'] > datetime.now():
                self.cache_stats['hits'] += 1
                self.cache_stats['local_hits'] += 1
                return cache_item['value']
            else:
                # 本地缓存过期，删除
                del self.local_cache[key]
        
        # 2. 检查Redis缓存
        try:
            cached_data = self.redis_client.get(key)
            if cached_data:
                value = pickle.loads(cached_data)
                
                # 更新本地缓存
                self.local_cache[key] = {
                    'value': value,
                    'expires': datetime.now() + timedelta(minutes=5)  # 本地缓存5分钟
                }
                
                self.cache_stats['hits'] += 1
                self.cache_stats['redis_hits'] += 1
                return value
        except Exception as e:
            logger.warning(f"Redis cache error: {e}")
        
        # 缓存未命中
        self.cache_stats['misses'] += 1
        return None
    
    async def set(self, key: str, value: Any, ttl: int = 3600):
        """设置缓存值"""
        try:
            # 设置Redis缓存
            serialized_value = pickle.dumps(value)
            self.redis_client.setex(key, ttl, serialized_value)
            
            # 设置本地缓存
            self.local_cache[key] = {
                'value': value,
                'expires': datetime.now() + timedelta(minutes=5)
            }
            
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
    
    async def delete(self, pattern: str):
        """删除匹配模式的缓存"""
        try:
            # 删除Redis缓存
            keys = self.redis_client.keys(pattern)
            if keys:
                self.redis_client.delete(*keys)
            
            # 删除本地缓存
            keys_to_delete = [k for k in self.local_cache.keys() if pattern in k]
            for key in keys_to_delete:
                del self.local_cache[key]
                
        except Exception as e:
            logger.warning(f"Cache delete error: {e}")
    
    def get_stats(self) -> Dict:
        """获取缓存统计信息"""
        total_requests = self.cache_stats['hits'] + self.cache_stats['misses']
        hit_rate = self.cache_stats['hits'] / total_requests if total_requests > 0 else 0
        
        return {
            'hit_rate': hit_rate,
            'total_requests': total_requests,
            'local_cache_size': len(self.local_cache),
            'redis_keys': len(self.redis_client.keys('rag_cache:*')),
            **self.cache_stats
        }

# 全局缓存管理器
cache_manager = CacheManager()

def cache_result(prefix: str, ttl: int = 3600):
    """缓存装饰器"""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # 生成缓存键
            cache_key = cache_manager._generate_cache_key(prefix, *args, **kwargs)
            
            # 尝试从缓存获取
            cached_result = await cache_manager.get(cache_key)
            if cached_result is not None:
                return cached_result
            
            # 执行函数
            result = await func(*args, **kwargs)
            
            # 缓存结果
            await cache_manager.set(cache_key, result, ttl)
            
            return result
        return wrapper
    return decorator
```

#### 8.1.2 智能缓存策略

```python
class SmartCacheStrategy:
    """智能缓存策略"""
    
    def __init__(self, cache_manager: CacheManager):
        self.cache_manager = cache_manager
        self.query_frequency = {}  # 查询频率统计
        self.embedding_cache = {}  # 嵌入向量缓存
    
    @cache_result("embedding", ttl=7200)  # 嵌入向量缓存2小时
    async def get_cached_embedding(self, text: str) -> np.ndarray:
        """获取缓存的嵌入向量"""
        # 这里会被装饰器拦截，实际不会执行
        pass
    
    async def cache_embedding(self, text: str, embedding: np.ndarray):
        """缓存嵌入向量"""
        cache_key = self.cache_manager._generate_cache_key("embedding", text)
        await self.cache_manager.set(cache_key, embedding, ttl=7200)
    
    @cache_result("search_results", ttl=1800)  # 搜索结果缓存30分钟
    async def get_cached_search_results(self, query: str, top_k: int, threshold: float) -> List[Dict]:
        """获取缓存的搜索结果"""
        pass
    
    async def cache_search_results(self, query: str, top_k: int, threshold: float, results: List[Dict]):
        """缓存搜索结果"""
        cache_key = self.cache_manager._generate_cache_key("search_results", query, top_k, threshold)
        await self.cache_manager.set(cache_key, results, ttl=1800)
    
    def update_query_frequency(self, query: str):
        """更新查询频率"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        self.query_frequency[query_hash] = self.query_frequency.get(query_hash, 0) + 1
    
    def get_hot_queries(self, limit: int = 10) -> List[tuple]:
        """获取热门查询"""
        return sorted(self.query_frequency.items(), key=lambda x: x[1], reverse=True)[:limit]
    
    async def preload_hot_queries(self):
        """预加载热门查询"""
        hot_queries = self.get_hot_queries()
        
        for query_hash, frequency in hot_queries:
            # 这里可以实现预加载逻辑
            # 例如预计算嵌入向量、预加载搜索结果等
            pass

# 集成到向量存储中
class CachedVectorStore(VectorStore):
    """带缓存的向量存储"""
    
    def __init__(self):
        super().__init__()
        self.cache_strategy = SmartCacheStrategy(cache_manager)
    
    async def search(self, query: str, top_k: int = 5, similarity_threshold: float = 0.3) -> List[Dict[str, Any]]:
        """带缓存的搜索"""
        # 更新查询频率
        self.cache_strategy.update_query_frequency(query)
        
        # 尝试从缓存获取搜索结果
        cached_results = await self.cache_strategy.get_cached_search_results(query, top_k, similarity_threshold)
        if cached_results is not None:
            logger.info(f"Cache hit for query: {query[:50]}...")
            return cached_results
        
        # 缓存未命中，执行搜索
        logger.info(f"Cache miss for query: {query[:50]}...")
        
        # 尝试获取缓存的嵌入向量
        query_embedding = await self.cache_strategy.get_cached_embedding(query)
        if query_embedding is None:
            # 生成嵌入向量
            query_embedding = await self._generate_embedding(query)
            # 缓存嵌入向量
            await self.cache_strategy.cache_embedding(query, query_embedding)
        
        # 执行向量搜索
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # 搜索相似向量
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        scores, indices = self.index.search(query_embedding, min(top_k * 2, self.index.ntotal))
        
        # 处理搜索结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS返回-1表示无效索引
                continue
            
            if similarity_threshold is not None and score < similarity_threshold:
                continue
            
            if idx < len(self.chunks):
                chunk_data = self.chunks[idx]
                results.append({
                    'content': chunk_data['content'],
                    'document_id': chunk_data['document_id'],
                    'metadata': chunk_data.get('metadata', {}),
                    'score': float(score)
                })
        
        # 限制返回结果数量
        results = results[:top_k]
        
        # 缓存搜索结果
        await self.cache_strategy.cache_search_results(query, top_k, similarity_threshold, results)
        
        return results
```

### 8.2 异步处理优化

#### 8.2.1 异步文档处理

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading

class AsyncDocumentProcessor:
    """异步文档处理器"""
    
    def __init__(self, max_workers: int = 4):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.processing_queue = asyncio.Queue()
        self.processing_status = {}  # 处理状态跟踪
        self.worker_tasks = []
        
    async def start_workers(self):
        """启动工作线程"""
        for i in range(4):  # 启动4个工作协程
            task = asyncio.create_task(self._worker(f"worker-{i}"))
            self.worker_tasks.append(task)
    
    async def stop_workers(self):
        """停止工作线程"""
        for task in self.worker_tasks:
            task.cancel()
        await asyncio.gather(*self.worker_tasks, return_exceptions=True)
    
    async def _worker(self, worker_name: str):
        """工作协程"""
        logger.info(f"Worker {worker_name} started")
        
        while True:
            try:
                # 从队列获取任务
                task_data = await self.processing_queue.get()
                
                if task_data is None:  # 停止信号
                    break
                
                document_id = task_data['document_id']
                file_path = task_data['file_path']
                filename = task_data['filename']
                
                logger.info(f"Worker {worker_name} processing {document_id}")
                
                # 更新处理状态
                self.processing_status[document_id] = {
                    'status': 'processing',
                    'worker': worker_name,
                    'start_time': datetime.now(),
                    'progress': 0
                }
                
                try:
                    # 执行文档处理
                    await self._process_document(document_id, file_path, filename)
                    
                    # 更新状态为完成
                    self.processing_status[document_id].update({
                        'status': 'completed',
                        'end_time': datetime.now(),
                        'progress': 100
                    })
                    
                except Exception as e:
                    logger.error(f"Document processing failed for {document_id}: {e}")
                    
                    # 更新状态为失败
                    self.processing_status[document_id].update({
                        'status': 'failed',
                        'error': str(e),
                        'end_time': datetime.now()
                    })
                
                finally:
                    # 标记任务完成
                    self.processing_queue.task_done()
                    
                    # 清理临时文件
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        
            except asyncio.CancelledError:
                logger.info(f"Worker {worker_name} cancelled")
                break
            except Exception as e:
                logger.error(f"Worker {worker_name} error: {e}")
    
    async def _process_document(self, document_id: str, file_path: str, filename: str):
        """处理单个文档"""
        # 初始化PDF处理器
        pdf_processor = PDFProcessor()
        
        # 更新进度：开始文本提取
        self.processing_status[document_id]['progress'] = 10
        
        # 在线程池中执行CPU密集型任务
        loop = asyncio.get_event_loop()
        
        # 提取文本
        text_content = await loop.run_in_executor(
            self.executor, 
            pdf_processor.extract_text_sync, 
            file_path
        )
        
        if not text_content.strip():
            raise ValueError(f"No text extracted from {filename}")
        
        # 更新进度：开始创建chunks
        self.processing_status[document_id]['progress'] = 40
        
        # 创建文档块
        chunks = await loop.run_in_executor(
            self.executor,
            pdf_processor.create_chunks,
            text_content,
            document_id
        )
        
        # 更新进度：开始向量化
        self.processing_status[document_id]['progress'] = 70
        
        # 添加到向量存储
        await vector_store.add_document(document_id, chunks)
        
        # 更新进度：完成
        self.processing_status[document_id]['progress'] = 100
        
        logger.info(f"Document processed successfully: {document_id} - {len(chunks)} chunks")
    
    async def submit_document(self, document_id: str, file_path: str, filename: str):
        """提交文档处理任务"""
        task_data = {
            'document_id': document_id,
            'file_path': file_path,
            'filename': filename
        }
        
        # 初始化处理状态
        self.processing_status[document_id] = {
            'status': 'queued',
            'submit_time': datetime.now(),
            'progress': 0
        }
        
        # 添加到处理队列
        await self.processing_queue.put(task_data)
        
        logger.info(f"Document submitted for processing: {document_id}")
    
    def get_processing_status(self, document_id: str) -> Dict:
        """获取处理状态"""
        return self.processing_status.get(document_id, {'status': 'not_found'})
    
    def get_queue_status(self) -> Dict:
        """获取队列状态"""
        return {
            'queue_size': self.processing_queue.qsize(),
            'active_workers': len([t for t in self.worker_tasks if not t.done()]),
            'processing_documents': len([s for s in self.processing_status.values() if s['status'] == 'processing']),
            'total_documents': len(self.processing_status)
        }

# 全局异步处理器
async_processor = AsyncDocumentProcessor()
```

#### 8.2.2 批量处理优化

```python
class BatchProcessor:
    """批量处理器"""
    
    def __init__(self, batch_size: int = 32, max_wait_time: float = 1.0):
        self.batch_size = batch_size
        self.max_wait_time = max_wait_time
        self.embedding_queue = asyncio.Queue()
        self.batch_results = {}
        self.processing_lock = asyncio.Lock()
        
    async def start_batch_processor(self):
        """启动批量处理器"""
        asyncio.create_task(self._batch_embedding_worker())
    
    async def _batch_embedding_worker(self):
        """批量嵌入处理工作协程"""
        while True:
            try:
                batch_items = []
                start_time = time.time()
                
                # 收集批量项目
                while len(batch_items) < self.batch_size:
                    try:
                        # 等待新项目或超时
                        timeout = self.max_wait_time - (time.time() - start_time)
                        if timeout <= 0:
                            break
                        
                        item = await asyncio.wait_for(
                            self.embedding_queue.get(), 
                            timeout=timeout
                        )
                        batch_items.append(item)
                        
                    except asyncio.TimeoutError:
                        break
                
                if batch_items:
                    await self._process_embedding_batch(batch_items)
                    
            except Exception as e:
                logger.error(f"Batch processing error: {e}")
                await asyncio.sleep(1)
    
    async def _process_embedding_batch(self, batch_items: List[Dict]):
        """处理嵌入批次"""
        try:
            # 提取文本
            texts = [item['text'] for item in batch_items]
            request_ids = [item['request_id'] for item in batch_items]
            
            # 批量生成嵌入
            embeddings = await self._generate_batch_embeddings(texts)
            
            # 分发结果
            for request_id, embedding in zip(request_ids, embeddings):
                if request_id in self.batch_results:
                    future = self.batch_results[request_id]
                    if not future.done():
                        future.set_result(embedding)
                    del self.batch_results[request_id]
                        
        except Exception as e:
            logger.error(f"Batch embedding processing failed: {e}")
            
            # 设置错误结果
            for item in batch_items:
                request_id = item['request_id']
                if request_id in self.batch_results:
                    future = self.batch_results[request_id]
                    if not future.done():
                        future.set_exception(e)
                    del self.batch_results[request_id]
    
    async def _generate_batch_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """批量生成嵌入向量"""
        loop = asyncio.get_event_loop()
        
        # 在线程池中执行
        embeddings = await loop.run_in_executor(
            None,
            lambda: vector_store.embedding_model.encode(texts, batch_size=len(texts))
        )
        
        return [emb for emb in embeddings]
    
    async def get_embedding(self, text: str) -> np.ndarray:
        """获取单个文本的嵌入向量（通过批量处理）"""
        request_id = str(uuid.uuid4())
        
        # 创建Future对象
        future = asyncio.Future()
        self.batch_results[request_id] = future
        
        # 添加到队列
        await self.embedding_queue.put({
            'text': text,
            'request_id': request_id
        })
        
        try:
            # 等待结果
            result = await asyncio.wait_for(future, timeout=30.0)
            return result
        except asyncio.TimeoutError:
            # 清理
            if request_id in self.batch_results:
                del self.batch_results[request_id]
            raise TimeoutError("Embedding generation timeout")

# 全局批量处理器
batch_processor = BatchProcessor()
```

### 8.3 监控与指标

#### 8.3.1 性能监控系统

```python
import psutil
import time
from dataclasses import dataclass
from typing import Dict, List
from collections import deque
import threading

@dataclass
class PerformanceMetrics:
    """性能指标数据类"""
    timestamp: float
    cpu_percent: float
    memory_usage: float
    memory_percent: float
    disk_usage: float
    network_io: Dict[str, int]
    active_connections: int
    response_time: float
    throughput: float
    error_rate: float

class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self, max_history: int = 1000):
        self.max_history = max_history
        self.metrics_history = deque(maxlen=max_history)
        self.request_times = deque(maxlen=1000)
        self.error_count = 0
        self.total_requests = 0
        self.start_time = time.time()
        self.monitoring = False
        self.monitor_thread = None
        
    def start_monitoring(self, interval: float = 5.0):
        """开始监控"""
        if self.monitoring:
            return
            
        self.monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
        logger.info("Performance monitoring started")
    
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        logger.info("Performance monitoring stopped")
    
    def _monitor_loop(self, interval: float):
        """监控循环"""
        while self.monitoring:
            try:
                metrics = self._collect_metrics()
                self.metrics_history.append(metrics)
                time.sleep(interval)
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
                time.sleep(interval)
    
    def _collect_metrics(self) -> PerformanceMetrics:
        """收集性能指标"""
        # CPU和内存信息
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # 网络IO
        network = psutil.net_io_counters()
        network_io = {
            'bytes_sent': network.bytes_sent,
            'bytes_recv': network.bytes_recv,
            'packets_sent': network.packets_sent,
            'packets_recv': network.packets_recv
        }
        
        # 连接数（估算）
        try:
            connections = len(psutil.net_connections())
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            connections = 0
        
        # 响应时间和吞吐量
        avg_response_time = self._calculate_avg_response_time()
        throughput = self._calculate_throughput()
        error_rate = self._calculate_error_rate()
        
        return PerformanceMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_usage=memory.used / 1024 / 1024,  # MB
            memory_percent=memory.percent,
            disk_usage=disk.percent,
            network_io=network_io,
            active_connections=connections,
            response_time=avg_response_time,
            throughput=throughput,
            error_rate=error_rate
        )
    
    def record_request(self, response_time: float, is_error: bool = False):
        """记录请求"""
        self.request_times.append(response_time)
        self.total_requests += 1
        if is_error:
            self.error_count += 1
    
    def _calculate_avg_response_time(self) -> float:
        """计算平均响应时间"""
        if not self.request_times:
            return 0.0
        return sum(self.request_times) / len(self.request_times)
    
    def _calculate_throughput(self) -> float:
        """计算吞吐量（请求/秒）"""
        uptime = time.time() - self.start_time
        if uptime <= 0:
            return 0.0
        return self.total_requests / uptime
    
    def _calculate_error_rate(self) -> float:
        """计算错误率"""
        if self.total_requests == 0:
            return 0.0
        return self.error_count / self.total_requests
    
    def get_current_metrics(self) -> Dict:
        """获取当前指标"""
        if not self.metrics_history:
            return {}
        
        latest = self.metrics_history[-1]
        return {
            'cpu_percent': latest.cpu_percent,
            'memory_usage_mb': latest.memory_usage,
            'memory_percent': latest.memory_percent,
            'disk_usage_percent': latest.disk_usage,
            'active_connections': latest.active_connections,
            'avg_response_time': latest.response_time,
            'throughput_rps': latest.throughput,
            'error_rate': latest.error_rate,
            'uptime_seconds': time.time() - self.start_time,
            'total_requests': self.total_requests
        }
    
    def get_metrics_history(self, minutes: int = 60) -> List[Dict]:
        """获取历史指标"""
        cutoff_time = time.time() - (minutes * 60)
        
        filtered_metrics = [
            {
                'timestamp': m.timestamp,
                'cpu_percent': m.cpu_percent,
                'memory_percent': m.memory_percent,
                'response_time': m.response_time,
                'throughput': m.throughput,
                'error_rate': m.error_rate
            }
            for m in self.metrics_history
            if m.timestamp >= cutoff_time
        ]
        
        return filtered_metrics
    
    def get_alerts(self) -> List[Dict]:
        """获取告警信息"""
        alerts = []
        
        if not self.metrics_history:
            return alerts
        
        latest = self.metrics_history[-1]
        
        # CPU告警
        if latest.cpu_percent > 80:
            alerts.append({
                'type': 'cpu_high',
                'level': 'warning' if latest.cpu_percent < 90 else 'critical',
                'message': f'CPU usage is {latest.cpu_percent:.1f}%',
                'timestamp': latest.timestamp
            })
        
        # 内存告警
        if latest.memory_percent > 80:
            alerts.append({
                'type': 'memory_high',
                'level': 'warning' if latest.memory_percent < 90 else 'critical',
                'message': f'Memory usage is {latest.memory_percent:.1f}%',
                'timestamp': latest.timestamp
            })
        
        # 响应时间告警
        if latest.response_time > 5.0:
            alerts.append({
                'type': 'response_time_high',
                'level': 'warning' if latest.response_time < 10.0 else 'critical',
                'message': f'Average response time is {latest.response_time:.2f}s',
                'timestamp': latest.timestamp
            })
        
        # 错误率告警
        if latest.error_rate > 0.05:  # 5%
            alerts.append({
                'type': 'error_rate_high',
                'level': 'warning' if latest.error_rate < 0.1 else 'critical',
                'message': f'Error rate is {latest.error_rate:.1%}',
                'timestamp': latest.timestamp
            })
        
        return alerts

# 全局性能监控器
performance_monitor = PerformanceMonitor()

# 监控中间件
@app.middleware("http")
async def monitoring_middleware(request: Request, call_next):
    """监控中间件"""
    start_time = time.time()
    
    try:
        response = await call_next(request)
        
        # 记录成功请求
        response_time = time.time() - start_time
        performance_monitor.record_request(response_time, is_error=False)
        
        return response
        
    except Exception as e:
        # 记录错误请求
        response_time = time.time() - start_time
        performance_monitor.record_request(response_time, is_error=True)
        raise

# 监控API端点
@app.get("/monitoring/metrics")
async def get_metrics():
    """获取监控指标"""
    return performance_monitor.get_current_metrics()

@app.get("/monitoring/history")
async def get_metrics_history(minutes: int = 60):
    """获取历史指标"""
    return performance_monitor.get_metrics_history(minutes)

@app.get("/monitoring/alerts")
async def get_alerts():
    """获取告警信息"""
    return performance_monitor.get_alerts()

@app.get("/monitoring/cache")
async def get_cache_stats():
    """获取缓存统计"""
    return cache_manager.get_stats()
```

---

## 9. 评估体系与改进策略

### 9.1 评估指标体系

#### 9.1.1 检索质量评估

```python
import numpy as np
from typing import List, Dict, Tuple, Set
from dataclasses import dataclass
from sklearn.metrics import precision_score, recall_score, f1_score
import json
import pandas as pd
from datetime import datetime

@dataclass
class EvaluationResult:
    """评估结果数据类"""
    query: str
    retrieved_docs: List[str]
    relevant_docs: List[str]
    precision: float
    recall: float
    f1_score: float
    hit_rate: float
    mrr: float  # Mean Reciprocal Rank
    ndcg: float  # Normalized Discounted Cumulative Gain
    response_time: float

class RetrievalEvaluator:
    """检索质量评估器"""
    
    def __init__(self):
        self.evaluation_history = []
        self.ground_truth = {}  # 存储标准答案
        
    def load_ground_truth(self, file_path: str):
        """加载标准答案数据集"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                self.ground_truth = json.load(f)
            logger.info(f"Loaded {len(self.ground_truth)} ground truth entries")
        except Exception as e:
            logger.error(f"Failed to load ground truth: {e}")
    
    def calculate_precision_recall(self, retrieved: List[str], relevant: List[str]) -> Tuple[float, float, float]:
        """计算精确率、召回率和F1分数"""
        if not retrieved:
            return 0.0, 0.0, 0.0
        
        retrieved_set = set(retrieved)
        relevant_set = set(relevant)
        
        # 计算交集
        intersection = retrieved_set.intersection(relevant_set)
        
        # 精确率：检索到的相关文档 / 检索到的总文档
        precision = len(intersection) / len(retrieved_set) if retrieved_set else 0.0
        
        # 召回率：检索到的相关文档 / 所有相关文档
        recall = len(intersection) / len(relevant_set) if relevant_set else 0.0
        
        # F1分数
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1
    
    def calculate_hit_rate(self, retrieved: List[str], relevant: List[str], k: int = 5) -> float:
        """计算Hit Rate@K"""
        if not relevant:
            return 0.0
        
        # 取前K个检索结果
        top_k_retrieved = set(retrieved[:k])
        relevant_set = set(relevant)
        
        # 如果前K个结果中有任何相关文档，则命中
        return 1.0 if top_k_retrieved.intersection(relevant_set) else 0.0
    
    def calculate_mrr(self, retrieved: List[str], relevant: List[str]) -> float:
        """计算Mean Reciprocal Rank"""
        if not relevant:
            return 0.0
        
        relevant_set = set(relevant)
        
        for i, doc in enumerate(retrieved):
            if doc in relevant_set:
                return 1.0 / (i + 1)  # 排名从1开始
        
        return 0.0
    
    def calculate_ndcg(self, retrieved: List[str], relevant: List[str], k: int = 5) -> float:
        """计算Normalized Discounted Cumulative Gain@K"""
        if not relevant:
            return 0.0
        
        relevant_set = set(relevant)
        
        # 计算DCG@K
        dcg = 0.0
        for i, doc in enumerate(retrieved[:k]):
            if doc in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 因为log2(1)=0
        
        # 计算IDCG@K（理想情况下的DCG）
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(relevant))))
        
        return dcg / idcg if idcg > 0 else 0.0
    
    async def evaluate_query(self, query: str, retrieved_docs: List[Dict], 
                           relevant_doc_ids: List[str] = None) -> EvaluationResult:
        """评估单个查询"""
        start_time = time.time()
        
        # 提取检索到的文档ID
        retrieved_doc_ids = [doc.get('document_id', '') for doc in retrieved_docs]
        
        # 如果没有提供相关文档，尝试从ground truth获取
        if relevant_doc_ids is None:
            relevant_doc_ids = self.ground_truth.get(query, [])
        
        # 计算各项指标
        precision, recall, f1 = self.calculate_precision_recall(retrieved_doc_ids, relevant_doc_ids)
        hit_rate = self.calculate_hit_rate(retrieved_doc_ids, relevant_doc_ids)
        mrr = self.calculate_mrr(retrieved_doc_ids, relevant_doc_ids)
        ndcg = self.calculate_ndcg(retrieved_doc_ids, relevant_doc_ids)
        
        response_time = time.time() - start_time
        
        result = EvaluationResult(
            query=query,
            retrieved_docs=retrieved_doc_ids,
            relevant_docs=relevant_doc_ids,
            precision=precision,
            recall=recall,
            f1_score=f1,
            hit_rate=hit_rate,
            mrr=mrr,
            ndcg=ndcg,
            response_time=response_time
        )
        
        self.evaluation_history.append(result)
        return result
    
    def get_aggregate_metrics(self, recent_n: int = None) -> Dict[str, float]:
        """获取聚合指标"""
        if not self.evaluation_history:
            return {}
        
        # 选择最近的N个评估结果
        results = self.evaluation_history[-recent_n:] if recent_n else self.evaluation_history
        
        if not results:
            return {}
        
        return {
            'avg_precision': np.mean([r.precision for r in results]),
            'avg_recall': np.mean([r.recall for r in results]),
            'avg_f1_score': np.mean([r.f1_score for r in results]),
            'avg_hit_rate': np.mean([r.hit_rate for r in results]),
            'avg_mrr': np.mean([r.mrr for r in results]),
            'avg_ndcg': np.mean([r.ndcg for r in results]),
            'avg_response_time': np.mean([r.response_time for r in results]),
            'total_queries': len(results)
        }
    
    def export_results(self, file_path: str):
        """导出评估结果"""
        try:
            results_data = []
            for result in self.evaluation_history:
                results_data.append({
                    'query': result.query,
                    'precision': result.precision,
                    'recall': result.recall,
                    'f1_score': result.f1_score,
                    'hit_rate': result.hit_rate,
                    'mrr': result.mrr,
                    'ndcg': result.ndcg,
                    'response_time': result.response_time,
                    'retrieved_count': len(result.retrieved_docs),
                    'relevant_count': len(result.relevant_docs)
                })
            
            df = pd.DataFrame(results_data)
            df.to_csv(file_path, index=False, encoding='utf-8')
            logger.info(f"Evaluation results exported to {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to export results: {e}")

# 全局评估器
retrieval_evaluator = RetrievalEvaluator()
```

#### 9.1.2 生成质量评估

```python
from transformers import pipeline
import re
from textstat import flesch_reading_ease, flesch_kincaid_grade
from rouge_score import rouge_scorer
from bert_score import score as bert_score

class GenerationEvaluator:
    """生成质量评估器"""
    
    def __init__(self):
        # 初始化评估工具
        try:
            self.sentiment_analyzer = pipeline("sentiment-analysis")
            self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        except Exception as e:
            logger.warning(f"Failed to initialize some evaluation tools: {e}")
            self.sentiment_analyzer = None
            self.rouge_scorer = None
    
    def evaluate_factual_consistency(self, generated_text: str, source_chunks: List[str]) -> float:
        """评估事实一致性"""
        if not source_chunks:
            return 0.0
        
        # 简单的基于关键词重叠的一致性检查
        generated_words = set(re.findall(r'\w+', generated_text.lower()))
        source_words = set()
        
        for chunk in source_chunks:
            chunk_words = set(re.findall(r'\w+', chunk.lower()))
            source_words.update(chunk_words)
        
        if not generated_words:
            return 0.0
        
        # 计算重叠率
        overlap = generated_words.intersection(source_words)
        consistency_score = len(overlap) / len(generated_words)
        
        return min(consistency_score, 1.0)
    
    def evaluate_hallucination(self, generated_text: str, source_chunks: List[str]) -> Dict[str, float]:
        """评估幻觉程度"""
        # 检测可能的幻觉指标
        hallucination_indicators = {
            'unsupported_claims': 0,
            'contradictions': 0,
            'fabricated_details': 0
        }
        
        # 简单的启发式检测
        generated_sentences = re.split(r'[.!?]+', generated_text)
        source_text = ' '.join(source_chunks).lower()
        
        for sentence in generated_sentences:
            sentence = sentence.strip().lower()
            if not sentence:
                continue
            
            # 检测数字和具体细节
            numbers_in_sentence = re.findall(r'\d+', sentence)
            for number in numbers_in_sentence:
                if number not in source_text:
                    hallucination_indicators['fabricated_details'] += 1
            
            # 检测专有名词
            proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', sentence)
            for noun in proper_nouns:
                if noun.lower() not in source_text:
                    hallucination_indicators['unsupported_claims'] += 1
        
        # 计算幻觉分数（越低越好）
        total_sentences = len([s for s in generated_sentences if s.strip()])
        if total_sentences == 0:
            return {'hallucination_score': 0.0, **hallucination_indicators}
        
        hallucination_score = sum(hallucination_indicators.values()) / total_sentences
        
        return {
            'hallucination_score': hallucination_score,
            **hallucination_indicators
        }
    
    def evaluate_relevance(self, generated_text: str, query: str) -> float:
        """评估回答相关性"""
        if not generated_text or not query:
            return 0.0
        
        # 使用简单的词汇重叠计算相关性
        query_words = set(re.findall(r'\w+', query.lower()))
        generated_words = set(re.findall(r'\w+', generated_text.lower()))
        
        if not query_words:
            return 0.0
        
        overlap = query_words.intersection(generated_words)
        relevance_score = len(overlap) / len(query_words)
        
        return min(relevance_score, 1.0)
    
    def evaluate_completeness(self, generated_text: str, query: str) -> float:
        """评估回答完整性"""
        # 基于文本长度和结构的完整性评估
        if not generated_text:
            return 0.0
        
        # 检查是否有结论性语句
        conclusion_patterns = [
            r'总之', r'综上所述', r'因此', r'所以', r'总的来说',
            r'in conclusion', r'therefore', r'thus', r'overall'
        ]
        
        has_conclusion = any(re.search(pattern, generated_text, re.IGNORECASE) 
                           for pattern in conclusion_patterns)
        
        # 检查文本长度（相对于查询的复杂度）
        query_complexity = len(re.findall(r'\w+', query))
        text_length = len(re.findall(r'\w+', generated_text))
        
        # 期望的最小长度（基于查询复杂度）
        expected_min_length = query_complexity * 3
        length_score = min(text_length / expected_min_length, 1.0) if expected_min_length > 0 else 0.0
        
        # 综合评分
        completeness_score = (length_score * 0.7) + (0.3 if has_conclusion else 0.0)
        
        return min(completeness_score, 1.0)
    
    def evaluate_readability(self, generated_text: str) -> Dict[str, float]:
        """评估可读性"""
        if not generated_text:
            return {'flesch_score': 0.0, 'grade_level': 0.0}
        
        try:
            flesch_score = flesch_reading_ease(generated_text)
            grade_level = flesch_kincaid_grade(generated_text)
            
            return {
                'flesch_score': flesch_score,
                'grade_level': grade_level
            }
        except Exception as e:
            logger.warning(f"Readability evaluation failed: {e}")
            return {'flesch_score': 0.0, 'grade_level': 0.0}
    
    def evaluate_rouge_scores(self, generated_text: str, reference_text: str) -> Dict[str, float]:
        """计算ROUGE分数"""
        if not self.rouge_scorer or not generated_text or not reference_text:
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        
        try:
            scores = self.rouge_scorer.score(reference_text, generated_text)
            return {
                'rouge1': scores['rouge1'].fmeasure,
                'rouge2': scores['rouge2'].fmeasure,
                'rougeL': scores['rougeL'].fmeasure
            }
        except Exception as e:
            logger.warning(f"ROUGE evaluation failed: {e}")
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    
    async def comprehensive_evaluation(self, generated_text: str, query: str, 
                                     source_chunks: List[str], reference_text: str = None) -> Dict[str, Any]:
        """综合评估"""
        evaluation_result = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'generated_text': generated_text,
            'source_chunks_count': len(source_chunks)
        }
        
        # 事实一致性
        evaluation_result['factual_consistency'] = self.evaluate_factual_consistency(generated_text, source_chunks)
        
        # 幻觉检测
        hallucination_result = self.evaluate_hallucination(generated_text, source_chunks)
        evaluation_result.update(hallucination_result)
        
        # 相关性
        evaluation_result['relevance'] = self.evaluate_relevance(generated_text, query)
        
        # 完整性
        evaluation_result['completeness'] = self.evaluate_completeness(generated_text, query)
        
        # 可读性
        readability_result = self.evaluate_readability(generated_text)
        evaluation_result.update(readability_result)
        
        # ROUGE分数（如果有参考文本）
        if reference_text:
            rouge_result = self.evaluate_rouge_scores(generated_text, reference_text)
            evaluation_result.update(rouge_result)
        
        # 计算综合分数
        evaluation_result['overall_score'] = self._calculate_overall_score(evaluation_result)
        
        return evaluation_result
    
    def _calculate_overall_score(self, evaluation_result: Dict[str, Any]) -> float:
        """计算综合分数"""
        weights = {
            'factual_consistency': 0.25,
            'relevance': 0.25,
            'completeness': 0.20,
            'hallucination_penalty': 0.15,  # 负向权重
            'readability_bonus': 0.15
        }
        
        score = 0.0
        
        # 正向指标
        score += evaluation_result.get('factual_consistency', 0) * weights['factual_consistency']
        score += evaluation_result.get('relevance', 0) * weights['relevance']
        score += evaluation_result.get('completeness', 0) * weights['completeness']
        
        # 幻觉惩罚
        hallucination_score = evaluation_result.get('hallucination_score', 0)
        score -= hallucination_score * weights['hallucination_penalty']
        
        # 可读性奖励（Flesch分数标准化）
        flesch_score = evaluation_result.get('flesch_score', 0)
        normalized_flesch = max(0, min(1, flesch_score / 100))  # 标准化到0-1
        score += normalized_flesch * weights['readability_bonus']
        
        return max(0.0, min(1.0, score))  # 确保分数在0-1之间

# 全局生成评估器
generation_evaluator = GenerationEvaluator()
```

### 9.2 自动化测试框架

#### 9.2.1 端到端测试

```python
import pytest
import asyncio
from typing import List, Dict, Any
import tempfile
import os
from unittest.mock import Mock, patch

class RAGTestFramework:
    """RAG系统测试框架"""
    
    def __init__(self):
        self.test_cases = []
        self.test_results = []
        
    def load_test_cases(self, file_path: str):
        """加载测试用例"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                self.test_cases = json.load(f)
            logger.info(f"Loaded {len(self.test_cases)} test cases")
        except Exception as e:
            logger.error(f"Failed to load test cases: {e}")
    
    async def run_single_test(self, test_case: Dict[str, Any]) -> Dict[str, Any]:
        """运行单个测试用例"""
        test_id = test_case.get('id', 'unknown')
        query = test_case.get('query', '')
        expected_docs = test_case.get('expected_docs', [])
        expected_answer = test_case.get('expected_answer', '')
        
        logger.info(f"Running test case: {test_id}")
        
        try:
            start_time = time.time()
            
            # 执行检索
            retrieved_docs = await vector_store.search(query, top_k=10)
            
            # 执行生成
            context_chunks = [doc['content'] for doc in retrieved_docs]
            generated_answer = await ollama_client.query(query, context_chunks)
            
            end_time = time.time()
            
            # 评估检索质量
            retrieval_result = await retrieval_evaluator.evaluate_query(
                query, retrieved_docs, expected_docs
            )
            
            # 评估生成质量
            generation_result = await generation_evaluator.comprehensive_evaluation(
                generated_answer, query, context_chunks, expected_answer
            )
            
            test_result = {
                'test_id': test_id,
                'query': query,
                'status': 'passed',
                'execution_time': end_time - start_time,
                'retrieval_metrics': {
                    'precision': retrieval_result.precision,
                    'recall': retrieval_result.recall,
                    'f1_score': retrieval_result.f1_score,
                    'hit_rate': retrieval_result.hit_rate,
                    'mrr': retrieval_result.mrr,
                    'ndcg': retrieval_result.ndcg
                },
                'generation_metrics': {
                    'factual_consistency': generation_result['factual_consistency'],
                    'relevance': generation_result['relevance'],
                    'completeness': generation_result['completeness'],
                    'hallucination_score': generation_result['hallucination_score'],
                    'overall_score': generation_result['overall_score']
                },
                'retrieved_docs_count': len(retrieved_docs),
                'generated_answer': generated_answer
            }
            
        except Exception as e:
            logger.error(f"Test case {test_id} failed: {e}")
            test_result = {
                'test_id': test_id,
                'query': query,
                'status': 'failed',
                'error': str(e),
                'execution_time': 0
            }
        
        return test_result
    
    async def run_all_tests(self) -> Dict[str, Any]:
        """运行所有测试用例"""
        if not self.test_cases:
            logger.warning("No test cases loaded")
            return {'status': 'no_tests', 'results': []}
        
        logger.info(f"Running {len(self.test_cases)} test cases")
        
        self.test_results = []
        start_time = time.time()
        
        # 并发执行测试（限制并发数）
        semaphore = asyncio.Semaphore(3)  # 最多3个并发测试
        
        async def run_with_semaphore(test_case):
            async with semaphore:
                return await self.run_single_test(test_case)
        
        tasks = [run_with_semaphore(test_case) for test_case in self.test_cases]
        self.test_results = await asyncio.gather(*tasks)
        
        end_time = time.time()
        
        # 计算统计信息
        passed_tests = [r for r in self.test_results if r.get('status') == 'passed']
        failed_tests = [r for r in self.test_results if r.get('status') == 'failed']
        
        # 计算平均指标
        avg_metrics = self._calculate_average_metrics(passed_tests)
        
        summary = {
            'status': 'completed',
            'total_tests': len(self.test_cases),
            'passed_tests': len(passed_tests),
            'failed_tests': len(failed_tests),
            'success_rate': len(passed_tests) / len(self.test_cases) if self.test_cases else 0,
            'total_execution_time': end_time - start_time,
            'average_metrics': avg_metrics,
            'results': self.test_results
        }
        
        return summary
    
    def _calculate_average_metrics(self, passed_tests: List[Dict]) -> Dict[str, float]:
        """计算平均指标"""
        if not passed_tests:
            return {}
        
        # 检索指标
        retrieval_metrics = {
            'avg_precision': np.mean([t['retrieval_metrics']['precision'] for t in passed_tests]),
            'avg_recall': np.mean([t['retrieval_metrics']['recall'] for t in passed_tests]),
            'avg_f1_score': np.mean([t['retrieval_metrics']['f1_score'] for t in passed_tests]),
            'avg_hit_rate': np.mean([t['retrieval_metrics']['hit_rate'] for t in passed_tests]),
            'avg_mrr': np.mean([t['retrieval_metrics']['mrr'] for t in passed_tests]),
            'avg_ndcg': np.mean([t['retrieval_metrics']['ndcg'] for t in passed_tests])
        }
        
        # 生成指标
        generation_metrics = {
            'avg_factual_consistency': np.mean([t['generation_metrics']['factual_consistency'] for t in passed_tests]),
            'avg_relevance': np.mean([t['generation_metrics']['relevance'] for t in passed_tests]),
            'avg_completeness': np.mean([t['generation_metrics']['completeness'] for t in passed_tests]),
            'avg_hallucination_score': np.mean([t['generation_metrics']['hallucination_score'] for t in passed_tests]),
            'avg_overall_score': np.mean([t['generation_metrics']['overall_score'] for t in passed_tests])
        }
        
        # 性能指标
        performance_metrics = {
            'avg_execution_time': np.mean([t['execution_time'] for t in passed_tests]),
            'avg_retrieved_docs': np.mean([t['retrieved_docs_count'] for t in passed_tests])
        }
        
        return {
            **retrieval_metrics,
            **generation_metrics,
            **performance_metrics
        }
    
    def export_test_report(self, file_path: str):
        """导出测试报告"""
        try:
            summary = self.run_all_tests()
            
            # 生成详细报告
            report = {
                'timestamp': datetime.now().isoformat(),
                'summary': summary,
                'detailed_results': self.test_results
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Test report exported to {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to export test report: {e}")

# 全局测试框架
test_framework = RAGTestFramework()
```

#### 9.2.2 性能基准测试

```python
class PerformanceBenchmark:
    """性能基准测试"""
    
    def __init__(self):
        self.benchmark_results = []
        
    async def benchmark_retrieval_speed(self, queries: List[str], iterations: int = 10) -> Dict[str, float]:
        """基准测试检索速度"""
        logger.info(f"Benchmarking retrieval speed with {len(queries)} queries, {iterations} iterations")
        
        all_times = []
        
        for iteration in range(iterations):
            iteration_times = []
            
            for query in queries:
                start_time = time.time()
                await vector_store.search(query, top_k=5)
                end_time = time.time()
                
                iteration_times.append(end_time - start_time)
            
            all_times.extend(iteration_times)
        
        return {
            'avg_retrieval_time': np.mean(all_times),
            'median_retrieval_time': np.median(all_times),
            'p95_retrieval_time': np.percentile(all_times, 95),
            'p99_retrieval_time': np.percentile(all_times, 99),
            'min_retrieval_time': np.min(all_times),
            'max_retrieval_time': np.max(all_times),
            'std_retrieval_time': np.std(all_times),
            'total_queries': len(all_times)
        }
    
    async def benchmark_generation_speed(self, query_context_pairs: List[Tuple[str, List[str]]], 
                                       iterations: int = 5) -> Dict[str, float]:
        """基准测试生成速度"""
        logger.info(f"Benchmarking generation speed with {len(query_context_pairs)} pairs, {iterations} iterations")
        
        all_times = []
        
        for iteration in range(iterations):
            for query, context_chunks in query_context_pairs:
                start_time = time.time()
                await ollama_client.query(query, context_chunks)
                end_time = time.time()
                
                all_times.append(end_time - start_time)
        
        return {
            'avg_generation_time': np.mean(all_times),
            'median_generation_time': np.median(all_times),
            'p95_generation_time': np.percentile(all_times, 95),
            'p99_generation_time': np.percentile(all_times, 99),
            'min_generation_time': np.min(all_times),
            'max_generation_time': np.max(all_times),
            'std_generation_time': np.std(all_times),
            'total_generations': len(all_times)
        }
    
    async def benchmark_end_to_end(self, queries: List[str], iterations: int = 5) -> Dict[str, float]:
        """端到端性能基准测试"""
        logger.info(f"Benchmarking end-to-end performance with {len(queries)} queries, {iterations} iterations")
        
        all_times = []
        retrieval_times = []
        generation_times = []
        
        for iteration in range(iterations):
            for query in queries:
                # 端到端计时
                e2e_start = time.time()
                
                # 检索计时
                retrieval_start = time.time()
                retrieved_docs = await vector_store.search(query, top_k=5)
                retrieval_end = time.time()
                
                # 生成计时
                generation_start = time.time()
                context_chunks = [doc['content'] for doc in retrieved_docs]
                await ollama_client.query(query, context_chunks)
                generation_end = time.time()
                
                e2e_end = time.time()
                
                all_times.append(e2e_end - e2e_start)
                retrieval_times.append(retrieval_end - retrieval_start)
                generation_times.append(generation_end - generation_start)
        
        return {
            'avg_e2e_time': np.mean(all_times),
            'median_e2e_time': np.median(all_times),
            'p95_e2e_time': np.percentile(all_times, 95),
            'p99_e2e_time': np.percentile(all_times, 99),
            'avg_retrieval_time': np.mean(retrieval_times),
            'avg_generation_time': np.mean(generation_times),
            'retrieval_ratio': np.mean(retrieval_times) / np.mean(all_times),
            'generation_ratio': np.mean(generation_times) / np.mean(all_times),
            'total_requests': len(all_times)
        }
    
    async def benchmark_concurrent_load(self, queries: List[str], concurrent_users: int = 10, 
                                      duration_seconds: int = 60) -> Dict[str, Any]:
        """并发负载基准测试"""
        logger.info(f"Benchmarking concurrent load: {concurrent_users} users, {duration_seconds}s duration")
        
        start_time = time.time()
        end_time = start_time + duration_seconds
        
        request_times = []
        error_count = 0
        total_requests = 0
        
        async def user_simulation(user_id: int):
            nonlocal request_times, error_count, total_requests
            
            while time.time() < end_time:
                query = queries[total_requests % len(queries)]
                
                try:
                    request_start = time.time()
                    
                    # 执行完整的RAG流程
                    retrieved_docs = await vector_store.search(query, top_k=5)
                    context_chunks = [doc['content'] for doc in retrieved_docs]
                    await ollama_client.query(query, context_chunks)
                    
                    request_end = time.time()
                    request_times.append(request_end - request_start)
                    
                except Exception as e:
                    logger.warning(f"User {user_id} request failed: {e}")
                    error_count += 1
                
                total_requests += 1
                
                # 短暂休息模拟真实用户行为
                await asyncio.sleep(0.1)
        
        # 启动并发用户
        tasks = [user_simulation(i) for i in range(concurrent_users)]
        await asyncio.gather(*tasks)
        
        actual_duration = time.time() - start_time
        
        return {
            'concurrent_users': concurrent_users,
            'duration_seconds': actual_duration,
            'total_requests': total_requests,
            'successful_requests': total_requests - error_count,
            'error_count': error_count,
            'error_rate': error_count / total_requests if total_requests > 0 else 0,
            'throughput_rps': total_requests / actual_duration,
            'avg_response_time': np.mean(request_times) if request_times else 0,
            'p95_response_time': np.percentile(request_times, 95) if request_times else 0,
            'p99_response_time': np.percentile(request_times, 99) if request_times else 0
        }
    
    async def run_comprehensive_benchmark(self, test_queries: List[str]) -> Dict[str, Any]:
        """运行综合基准测试"""
        logger.info("Starting comprehensive performance benchmark")
        
        benchmark_results = {
            'timestamp': datetime.now().isoformat(),
            'test_queries_count': len(test_queries)
        }
        
        # 检索速度基准
        benchmark_results['retrieval_benchmark'] = await self.benchmark_retrieval_speed(test_queries)
        
        # 生成速度基准（需要先获取一些上下文）
        query_context_pairs = []
        for query in test_queries[:10]:  # 限制数量以节省时间
            docs = await vector_store.search(query, top_k=3)
            context = [doc['content'] for doc in docs]
            query_context_pairs.append((query, context))
        
        benchmark_results['generation_benchmark'] = await self.benchmark_generation_speed(query_context_pairs)
        
        # 端到端基准
        benchmark_results['e2e_benchmark'] = await self.benchmark_end_to_end(test_queries[:20])
        
        # 并发负载基准
        benchmark_results['load_benchmark'] = await self.benchmark_concurrent_load(
            test_queries[:10], concurrent_users=5, duration_seconds=30
        )
        
        self.benchmark_results.append(benchmark_results)
        
        return benchmark_results
    
    def export_benchmark_report(self, file_path: str):
        """导出基准测试报告"""
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.benchmark_results, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Benchmark report exported to {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to export benchmark report: {e}")

# 全局性能基准测试器
performance_benchmark = PerformanceBenchmark()
```

### 9.3 持续改进机制

#### 9.3.1 A/B测试框架

```python
import random
from enum import Enum
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import hashlib

class ExperimentStatus(Enum):
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"

@dataclass
class ExperimentConfig:
    """实验配置"""
    experiment_id: str
    name: str
    description: str
    traffic_allocation: float  # 0.0-1.0
    control_config: Dict[str, Any]
    treatment_config: Dict[str, Any]
    success_metrics: List[str]
    minimum_sample_size: int
    max_duration_days: int
    status: ExperimentStatus = ExperimentStatus.DRAFT

class ABTestFramework:
    """A/B测试框架"""
    
    def __init__(self):
        self.experiments = {}
        self.experiment_results = {}
        
    def create_experiment(self, config: ExperimentConfig) -> str:
        """创建实验"""
        self.experiments[config.experiment_id] = config
        self.experiment_results[config.experiment_id] = {
            'control_group': [],
            'treatment_group': [],
            'start_time': None,
            'end_time': None
        }
        
        logger.info(f"Created experiment: {config.experiment_id}")
        return config.experiment_id
    
    def start_experiment(self, experiment_id: str):
        """启动实验"""
        if experiment_id not in self.experiments:
            raise ValueError(f"Experiment {experiment_id} not found")
        
        self.experiments[experiment_id].status = ExperimentStatus.RUNNING
        self.experiment_results[experiment_id]['start_time'] = datetime.now()
        
        logger.info(f"Started experiment: {experiment_id}")
    
    def assign_user_to_group(self, user_id: str, experiment_id: str) -> str:
        """将用户分配到实验组"""
        if experiment_id not in self.experiments:
            return "control"  # 默认控制组
        
        experiment = self.experiments[experiment_id]
        
        if experiment.status != ExperimentStatus.RUNNING:
            return "control"
        
        # 使用用户ID和实验ID的哈希值确保一致性分配
        hash_input = f"{user_id}_{experiment_id}"
        hash_value = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        
        # 根据流量分配决定是否参与实验
        if (hash_value % 100) / 100.0 > experiment.traffic_allocation:
            return "control"
        
        # 在参与实验的用户中随机分配
        return "treatment" if (hash_value % 2) == 0 else "control"
    
    def get_experiment_config(self, user_id: str, experiment_id: str) -> Dict[str, Any]:
        """获取用户的实验配置"""
        if experiment_id not in self.experiments:
            return {}
        
        experiment = self.experiments[experiment_id]
        group = self.assign_user_to_group(user_id, experiment_id)
        
        if group == "treatment":
            return experiment.treatment_config
        else:
            return experiment.control_config
    
    def record_experiment_result(self, user_id: str, experiment_id: str, 
                               metrics: Dict[str, float]):
        """记录实验结果"""
        if experiment_id not in self.experiments:
            return
        
        group = self.assign_user_to_group(user_id, experiment_id)
        
        result_entry = {
            'user_id': user_id,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        }
        
        if group == "treatment":
            self.experiment_results[experiment_id]['treatment_group'].append(result_entry)
        else:
            self.experiment_results[experiment_id]['control_group'].append(result_entry)
    
    def analyze_experiment(self, experiment_id: str) -> Dict[str, Any]:
        """分析实验结果"""
        if experiment_id not in self.experiments:
            return {}
        
        experiment = self.experiments[experiment_id]
        results = self.experiment_results[experiment_id]
        
        control_data = results['control_group']
        treatment_data = results['treatment_group']
        
        if not control_data or not treatment_data:
            return {'status': 'insufficient_data'}
        
        analysis = {
            'experiment_id': experiment_id,
            'control_sample_size': len(control_data),
            'treatment_sample_size': len(treatment_data),
            'metrics_comparison': {}
        }
        
        # 分析每个成功指标
        for metric in experiment.success_metrics:
            control_values = [entry['metrics'].get(metric, 0) for entry in control_data]
            treatment_values = [entry['metrics'].get(metric, 0) for entry in treatment_data]
            
            if control_values and treatment_values:
                control_mean = np.mean(control_values)
                treatment_mean = np.mean(treatment_values)
                
                # 简单的统计显著性检验（实际应用中应使用更严格的方法）
                improvement = (treatment_mean - control_mean) / control_mean if control_mean != 0 else 0
                
                analysis['metrics_comparison'][metric] = {
                    'control_mean': control_mean,
                    'treatment_mean': treatment_mean,
                    'improvement_percentage': improvement * 100,
                    'control_std': np.std(control_values),
                    'treatment_std': np.std(treatment_values)
                }
        
        return analysis
    
    def stop_experiment(self, experiment_id: str, reason: str = "completed"):
        """停止实验"""
        if experiment_id not in self.experiments:
            return
        
        if reason == "completed":
            self.experiments[experiment_id].status = ExperimentStatus.COMPLETED
        else:
            self.experiments[experiment_id].status = ExperimentStatus.CANCELLED
        
        self.experiment_results[experiment_id]['end_time'] = datetime.now()
        
        logger.info(f"Stopped experiment {experiment_id}: {reason}")

# 全局A/B测试框架
ab_test_framework = ABTestFramework()
```

#### 9.3.2 反馈循环与模型更新

```python
class FeedbackLoop:
    """反馈循环系统"""
    
    def __init__(self):
        self.feedback_data = []
        self.model_versions = {}
        self.update_triggers = {
            'feedback_threshold': 100,  # 收集到100条反馈后触发更新
            'performance_degradation': 0.1,  # 性能下降10%时触发
            'time_interval_days': 7  # 每7天检查一次
        }
        
    def collect_user_feedback(self, query: str, response: str, 
                            rating: int, feedback_text: str = ""):
        """收集用户反馈"""
        feedback_entry = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'response': response,
            'rating': rating,  # 1-5分
            'feedback_text': feedback_text,
            'session_id': self._get_session_id()
        }
        
        self.feedback_data.append(feedback_entry)
        
        # 检查是否需要触发模型更新
        self._check_update_triggers()
    
    def collect_implicit_feedback(self, query: str, response: str, 
                                user_actions: Dict[str, Any]):
        """收集隐式反馈"""
        # 基于用户行为推断满意度
        satisfaction_score = self._calculate_implicit_satisfaction(user_actions)
        
        feedback_entry = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'response': response,
            'implicit_rating': satisfaction_score,
            'user_actions': user_actions,
            'feedback_type': 'implicit'
        }
        
        self.feedback_data.append(feedback_entry)
    
    def _calculate_implicit_satisfaction(self, user_actions: Dict[str, Any]) -> float:
        """基于用户行为计算满意度"""
        score = 3.0  # 基础分数
        
        # 阅读时间（正相关）
        reading_time = user_actions.get('reading_time_seconds', 0)
        if reading_time > 30:
            score += 0.5
        elif reading_time < 10:
            score -= 0.5
        
        # 是否复制内容（正相关）
        if user_actions.get('copied_content', False):
            score += 0.3
        
        # 是否立即提出新问题（可能表示不满意）
        if user_actions.get('immediate_followup', False):
            score -= 0.2
        
        # 是否点击了相关链接（正相关）
        if user_actions.get('clicked_links', 0) > 0:
            score += 0.2
        
        return max(1.0, min(5.0, score))
    
    def _check_update_triggers(self):
        """检查是否需要触发模型更新"""
        # 反馈数量触发
        if len(self.feedback_data) >= self.update_triggers['feedback_threshold']:
            self._trigger_model_update("feedback_threshold")
        
        # 性能下降触发
        recent_performance = self._calculate_recent_performance()
        if recent_performance < 0.9:  # 假设基准性能为1.0
            self._trigger_model_update("performance_degradation")
    
    def _calculate_recent_performance(self) -> float:
        """计算最近的性能指标"""
        if not self.feedback_data:
            return 1.0
        
        # 取最近50条反馈
        recent_feedback = self.feedback_data[-50:]
        
        ratings = []
        for feedback in recent_feedback:
            if 'rating' in feedback:
                ratings.append(feedback['rating'])
            elif 'implicit_rating' in feedback:
                ratings.append(feedback['implicit_rating'])
        
        if not ratings:
            return 1.0
        
        # 标准化到0-1范围
        avg_rating = np.mean(ratings)
        return avg_rating / 5.0
    
    def _trigger_model_update(self, trigger_reason: str):
        """触发模型更新"""
        logger.info(f"Triggering model update due to: {trigger_reason}")
        
        # 分析反馈数据
        analysis = self._analyze_feedback_data()
        
        # 生成改进建议
        improvements = self._generate_improvement_suggestions(analysis)
        
        # 记录更新事件
        update_event = {
            'timestamp': datetime.now().isoformat(),
            'trigger_reason': trigger_reason,
            'feedback_count': len(self.feedback_data),
            'analysis': analysis,
            'improvements': improvements
        }
        
        # 这里可以集成自动化的模型重训练流程
        self._schedule_model_retraining(update_event)
    
    def _analyze_feedback_data(self) -> Dict[str, Any]:
        """分析反馈数据"""
        if not self.feedback_data:
            return {}
        
        # 评分分布
        ratings = []
        for feedback in self.feedback_data:
            if 'rating' in feedback:
                ratings.append(feedback['rating'])
            elif 'implicit_rating' in feedback:
                ratings.append(feedback['implicit_rating'])
        
        # 常见问题类型
        query_types = {}
        for feedback in self.feedback_data:
            query = feedback['query'].lower()
            # 简单的问题分类
            if any(word in query for word in ['什么', 'what', '是什么']):
                query_types['definition'] = query_types.get('definition', 0) + 1
            elif any(word in query for word in ['如何', 'how', '怎么']):
                query_types['how_to'] = query_types.get('how_to', 0) + 1
            elif any(word in query for word in ['为什么', 'why', '原因']):
                query_types['explanation'] = query_types.get('explanation', 0) + 1
            else:
                query_types['other'] = query_types.get('other', 0) + 1
        
        # 低分反馈的文本分析
        low_rating_feedback = [f for f in self.feedback_data 
                             if f.get('rating', f.get('implicit_rating', 5)) < 3]
        
        common_issues = []
        for feedback in low_rating_feedback:
            if feedback.get('feedback_text'):
                # 简单的关键词提取
                text = feedback['feedback_text'].lower()
                if '不准确' in text or 'inaccurate' in text:
                    common_issues.append('accuracy')
                elif '不完整' in text or 'incomplete' in text:
                    common_issues.append('completeness')
                elif '不相关' in text or 'irrelevant' in text:
                    common_issues.append('relevance')
        
        return {
            'total_feedback': len(self.feedback_data),
            'average_rating': np.mean(ratings) if ratings else 0,
            'rating_distribution': {i: ratings.count(i) for i in range(1, 6)},
            'query_type_distribution': query_types,
            'common_issues': common_issues,
            'low_rating_percentage': len(low_rating_feedback) / len(self.feedback_data) * 100
        }
    
    def _generate_improvement_suggestions(self, analysis: Dict[str, Any]) -> List[str]:
        """生成改进建议"""
        suggestions = []
        
        # 基于评分的建议
        if analysis.get('average_rating', 0) < 3.5:
            suggestions.append("Overall satisfaction is low, consider comprehensive model retraining")
        
        # 基于常见问题的建议
        common_issues = analysis.get('common_issues', [])
        if 'accuracy' in common_issues:
            suggestions.append("Improve factual accuracy through better source verification")
        if 'completeness' in common_issues:
            suggestions.append("Enhance response completeness by retrieving more context")
        if 'relevance' in common_issues:
            suggestions.append("Improve retrieval relevance through query understanding")
        
        # 基于查询类型的建议
        query_types = analysis.get('query_type_distribution', {})
        if query_types.get('how_to', 0) > query_types.get('definition', 0):
            suggestions.append("Focus on improving step-by-step instruction generation")
        
        return suggestions
    
    def _schedule_model_retraining(self, update_event: Dict[str, Any]):
        """安排模型重训练"""
        # 这里可以集成到CI/CD流程中
        logger.info("Scheduling model retraining with the following improvements:")
        for improvement in update_event['improvements']:
            logger.info(f"  - {improvement}")
        
        # 实际实现中，这里会触发：
        # 1. 数据准备和清洗
        # 2. 模型重训练
        # 3. 验证和测试
        # 4. 渐进式部署
    
    def get_feedback_summary(self, days: int = 30) -> Dict[str, Any]:
        """获取反馈摘要"""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        recent_feedback = [
            f for f in self.feedback_data 
            if datetime.fromisoformat(f['timestamp']) > cutoff_date
        ]
        
        if not recent_feedback:
            return {'message': 'No feedback data available'}
        
        ratings = []
        for feedback in recent_feedback:
            if 'rating' in feedback:
                ratings.append(feedback['rating'])
            elif 'implicit_rating' in feedback:
                ratings.append(feedback['implicit_rating'])
        
        return {
            'period_days': days,
            'total_feedback': len(recent_feedback),
            'average_rating': np.mean(ratings) if ratings else 0,
            'rating_trend': self._calculate_rating_trend(recent_feedback),
            'top_issues': self._get_top_issues(recent_feedback)
        }
    
    def _calculate_rating_trend(self, feedback_data: List[Dict]) -> str:
        """计算评分趋势"""
        if len(feedback_data) < 10:
            return "insufficient_data"
        
        # 分为前半部分和后半部分
        mid_point = len(feedback_data) // 2
        early_ratings = []
        late_ratings = []
        
        for i, feedback in enumerate(feedback_data):
            rating = feedback.get('rating', feedback.get('implicit_rating', 0))
            if i < mid_point:
                early_ratings.append(rating)
            else:
                late_ratings.append(rating)
        
        if not early_ratings or not late_ratings:
            return "insufficient_data"
        
        early_avg = np.mean(early_ratings)
        late_avg = np.mean(late_ratings)
        
        if late_avg > early_avg + 0.2:
            return "improving"
        elif late_avg < early_avg - 0.2:
            return "declining"
        else:
            return "stable"
    
    def _get_top_issues(self, feedback_data: List[Dict]) -> List[str]:
        """获取主要问题"""
        issues = []
        
        for feedback in feedback_data:
            if feedback.get('feedback_text'):
                text = feedback['feedback_text'].lower()
                if any(word in text for word in ['错误', 'error', '不对', 'wrong']):
                    issues.append('accuracy')
                elif any(word in text for word in ['慢', 'slow', '延迟', 'delay']):
                    issues.append('performance')
                elif any(word in text for word in ['不懂', 'confusing', 'unclear']):
                    issues.append('clarity')
        
        # 统计并返回最常见的问题
        issue_counts = {}
        for issue in issues:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
        
        return sorted(issue_counts.keys(), key=lambda x: issue_counts[x], reverse=True)[:3]

# 全局反馈循环
feedback_loop = FeedbackLoop()
```

---

## 10. 改进路线图与未来发展

### 10.1 短期改进计划（1-3个月）

#### 10.1.1 检索优化

**1. 混合检索实现**
- **目标**：集成BM25稀疏检索，实现Dense + Sparse混合检索
- **技术方案**：
  ```python
  # 实现计划
  class HybridRetriever:
      def __init__(self):
          self.dense_retriever = vector_store  # 现有的向量检索
          self.sparse_retriever = BM25Retriever()  # 新增BM25检索
          self.fusion_weights = {'dense': 0.7, 'sparse': 0.3}
      
      async def hybrid_search(self, query: str, top_k: int = 10):
          # 并行执行两种检索
          dense_results = await self.dense_retriever.search(query, top_k * 2)
          sparse_results = await self.sparse_retriever.search(query, top_k * 2)
          
          # 结果融合
          fused_results = self.fuse_results(dense_results, sparse_results)
          return fused_results[:top_k]
  ```
- **预期效果**：检索准确率提升15-20%
- **实施时间**：4-6周

**2. 查询理解增强**
- **目标**：改进查询预处理和意图识别
- **技术方案**：
  - 查询扩展（同义词、相关词）
  - 查询重写（纠错、标准化）
  - 意图分类（事实查询、操作指导、解释说明）
- **预期效果**：查询理解准确率提升10-15%
- **实施时间**：2-3周

#### 10.1.2 生成质量提升

**1. Prompt工程优化**
- **目标**：设计更精确的Prompt模板
- **技术方案**：
  ```python
  # 改进的Prompt模板
  ENHANCED_PROMPT_TEMPLATE = """
  你是一个专业的文档助手。请基于以下文档内容回答用户问题。
  
  ## 回答要求：
  1. 准确性：严格基于提供的文档内容
  2. 完整性：全面回答问题的各个方面
  3. 结构化：使用清晰的段落和列表
  4. 引用：标注信息来源
  
  ## 文档内容：
  {context}
  
  ## 用户问题：
  {question}
  
  ## 回答：
  请按照以下结构回答：
  
  **核心答案：**
  [直接回答问题]
  
  **详细说明：**
  [提供详细解释]
  
  **相关信息：**
  [补充相关内容]
  
  如果文档中没有相关信息，请明确说明"根据提供的文档，无法找到相关信息"。
  """
  ```
- **预期效果**：回答质量提升20-25%
- **实施时间**：1-2周

**2. 上下文优化**
- **目标**：改进上下文选择和组织策略
- **技术方案**：
  - 上下文重排序
  - 冗余信息去除
  - 上下文长度自适应
- **预期效果**：生成相关性提升15-20%
- **实施时间**：2-3周

#### 10.1.3 性能优化

**1. 缓存系统实现**
- **目标**：减少重复计算，提升响应速度
- **技术方案**：
  - 查询结果缓存
  - 向量嵌入缓存
  - 智能缓存策略
- **预期效果**：响应时间减少30-40%
- **实施时间**：2-3周

**2. 异步处理优化**
- **目标**：提升并发处理能力
- **技术方案**：
  - 异步文档处理
  - 批量向量化
  - 连接池优化
- **预期效果**：并发处理能力提升50%
- **实施时间**：3-4周

### 10.2 中期发展计划（3-6个月）

#### 10.2.1 高级检索技术

**1. 重排序（Rerank）集成**
- **目标**：使用CrossEncoder模型对检索结果重排序
- **技术方案**：
  ```python
  from sentence_transformers import CrossEncoder
  
  class RerankerModule:
      def __init__(self):
          self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
      
      def rerank(self, query: str, candidates: List[str], top_k: int = 5):
          # 计算查询与候选文档的相关性分数
          pairs = [(query, candidate) for candidate in candidates]
          scores = self.reranker.predict(pairs)
          
          # 根据分数重排序
          ranked_results = sorted(zip(candidates, scores), 
                                key=lambda x: x[1], reverse=True)
          return ranked_results[:top_k]
  ```
- **预期效果**：检索精度提升25-30%
- **实施时间**：6-8周

**2. 语义切分优化**
- **目标**：实现基于语义的智能文档切分
- **技术方案**：
  - 句子级语义相似度计算
  - 主题边界检测
  - 自适应chunk大小
- **预期效果**：文档切分质量提升20-25%
- **实施时间**：4-6周

#### 10.2.2 多模态支持

**1. 图像内容理解**
- **目标**：支持PDF中图像、图表的内容提取和理解
- **技术方案**：
  - OCR文字识别
  - 图表结构分析
  - 图像描述生成
- **预期效果**：文档理解覆盖率提升40%
- **实施时间**：8-10周

**2. 表格数据处理**
- **目标**：增强表格数据的提取和查询能力
- **技术方案**：
  - 表格结构识别
  - 表格内容向量化
  - 结构化查询支持
- **预期效果**：表格查询准确率达到85%+
- **实施时间**：6-8周

#### 10.2.3 智能对话能力

**1. 多轮对话支持**
- **目标**：实现上下文感知的多轮对话
- **技术方案**：
  ```python
  class ConversationManager:
      def __init__(self):
          self.conversation_history = {}
          self.context_window = 5  # 保持最近5轮对话
      
      def process_query(self, session_id: str, query: str):
          # 获取对话历史
          history = self.conversation_history.get(session_id, [])
          
          # 构建上下文感知的查询
          contextualized_query = self.build_context_query(query, history)
          
          # 执行RAG流程
          response = self.rag_pipeline(contextualized_query)
          
          # 更新对话历史
          self.update_history(session_id, query, response)
          
          return response
  ```
- **预期效果**：对话连贯性提升60%
- **实施时间**：6-8周

**2. 个性化推荐**
- **目标**：基于用户历史提供个性化内容推荐
- **技术方案**：
  - 用户画像构建
  - 兴趣模型训练
  - 个性化排序
- **预期效果**：用户满意度提升30%
- **实施时间**：8-10周

### 10.3 长期愿景（6-12个月）

#### 10.3.1 企业级功能

**1. 多租户架构**
- **目标**：支持多个组织独立使用
- **技术方案**：
  - 数据隔离
  - 权限管理
  - 资源配额
  - 自定义配置
- **预期效果**：支持100+企业用户
- **实施时间**：12-16周

**2. 高可用部署**
- **目标**：实现生产级高可用部署
- **技术方案**：
  - 微服务架构
  - 负载均衡
  - 故障转移
  - 监控告警
- **预期效果**：99.9%可用性
- **实施时间**：10-12周

#### 10.3.2 AI能力增强

**1. 自适应学习**
- **目标**：系统能够从用户反馈中自动学习和改进
- **技术方案**：
  - 在线学习算法
  - 增量模型更新
  - A/B测试框架
  - 自动化评估
- **预期效果**：系统性能持续提升
- **实施时间**：16-20周

**2. 知识图谱集成**
- **目标**：构建领域知识图谱，增强推理能力
- **技术方案**：
  - 实体识别和链接
  - 关系抽取
  - 图谱推理
  - 知识融合
- **预期效果**：推理准确率提升40%
- **实施时间**：20-24周

#### 10.3.3 生态系统建设

**1. API生态**
- **目标**：构建完整的API生态系统
- **技术方案**：
  - RESTful API
  - GraphQL支持
  - SDK开发
  - 开发者文档
- **预期效果**：支持第三方集成
- **实施时间**：8-10周

**2. 插件系统**
- **目标**：支持第三方插件扩展
- **技术方案**：
  - 插件架构设计
  - 插件市场
  - 安全沙箱
  - 版本管理
- **预期效果**：生态系统活跃度提升
- **实施时间**：12-16周

### 10.4 技术债务管理

#### 10.4.1 代码质量提升

**1. 重构计划**
- **目标**：提升代码可维护性和扩展性
- **重点领域**：
  - 模块化设计
  - 接口标准化
  - 错误处理
  - 日志系统
- **实施策略**：渐进式重构，确保系统稳定性

**2. 测试覆盖率**
- **目标**：达到90%+的测试覆盖率
- **测试类型**：
  - 单元测试
  - 集成测试
  - 端到端测试
  - 性能测试
- **自动化**：CI/CD集成，自动化测试执行

#### 10.4.2 文档完善

**1. 技术文档**
- **API文档**：完整的API参考文档
- **架构文档**：系统架构和设计文档
- **部署文档**：详细的部署和运维指南
- **开发文档**：开发环境搭建和贡献指南

**2. 用户文档**
- **用户手册**：详细的功能使用说明
- **最佳实践**：使用场景和优化建议
- **FAQ**：常见问题和解决方案
- **视频教程**：可视化的操作指导

### 10.5 性能基准与目标

#### 10.5.1 当前性能基线

| 指标 | 当前值 | 短期目标 | 中期目标 | 长期目标 |
|------|--------|----------|----------|----------|
| 检索精度(P@5) | 65% | 75% | 85% | 90% |
| 检索召回率(R@10) | 70% | 80% | 88% | 92% |
| 响应时间(P95) | 3.5s | 2.5s | 1.8s | 1.2s |
| 并发处理能力 | 50 QPS | 75 QPS | 150 QPS | 300 QPS |
| 生成质量评分 | 3.2/5 | 3.8/5 | 4.2/5 | 4.5/5 |
| 系统可用性 | 95% | 98% | 99.5% | 99.9% |

#### 10.5.2 评估方法

**1. 自动化评估**
- **持续集成**：每次代码提交触发性能测试
- **基准测试**：定期运行标准化测试套件
- **回归测试**：确保新功能不影响现有性能

**2. 用户反馈**
- **满意度调查**：定期收集用户满意度数据
- **使用分析**：分析用户行为和使用模式
- **A/B测试**：对比不同版本的性能表现

---

## 11. 总结与展望

### 11.1 技术成果总结

本文档详细阐述了dotOCR RAG系统的完整技术实现，涵盖了从基础架构到高级优化的各个层面：

#### 11.1.1 核心技术栈

**文档处理层**
- **OCR技术**：集成dots.ocr和PyMuPDF，实现高精度文本提取
- **智能切分**：基于段落边界的固定大小切分策略，平衡语义完整性和检索效率
- **预处理优化**：文本清洗、格式标准化、元数据提取

**向量化层**
- **嵌入模型**：分层降级策略，优先使用高质量模型，确保系统鲁棒性
- **向量索引**：FAISS IndexFlatIP，支持余弦相似度的高效检索
- **数据持久化**：完整的存储和一致性验证机制

**检索层**
- **Dense检索**：基于语义向量的相似度搜索
- **混合检索**：Dense + BM25的融合策略（规划中）
- **重排序**：CrossEncoder模型的精确排序（规划中）

**生成层**
- **Ollama集成**：灵活的本地LLM部署和管理
- **Prompt工程**：精心设计的提示模板，确保高质量输出
- **流式响应**：实时的用户体验优化

**系统集成层**
- **FastAPI后端**：高性能的异步API服务
- **Streamlit前端**：直观的用户交互界面
- **监控系统**：全面的性能和健康状态监控

#### 11.1.2 技术特色

**1. 实用性导向**
- 基于真实业务需求设计
- 注重系统稳定性和可维护性
- 提供完整的错误处理和降级机制

**2. 可扩展架构**
- 模块化设计，便于功能扩展
- 插件化的组件接口
- 支持水平扩展的架构设计

**3. 性能优化**
- 多层缓存策略
- 异步处理优化
- 批量操作支持

**4. 质量保证**
- 完整的评估体系
- 自动化测试框架
- 持续改进机制

### 11.2 学习价值与应用场景

#### 11.2.1 对RAG初学者的价值

**1. 系统性学习路径**
- 从基础概念到高级实现的完整覆盖
- 理论与实践相结合的深度解析
- 真实代码示例和最佳实践

**2. 实战经验分享**
- 常见问题和解决方案
- 性能优化的具体方法
- 生产环境的部署考虑

**3. 技术栈选择指导**
- 不同技术方案的对比分析
- 选择标准和决策依据
- 未来发展趋势的考虑

#### 11.2.2 应用场景扩展

**1. 企业知识管理**
- 内部文档检索和问答
- 政策制度的智能解读
- 培训材料的个性化推荐

**2. 客户服务**
- 智能客服系统
- 产品手册查询
- 技术支持自动化

**3. 教育培训**
- 个性化学习助手
- 课程内容问答
- 学习进度跟踪

**4. 法律合规**
- 法规条文检索
- 合同条款分析
- 合规性检查

### 11.3 技术发展趋势

#### 11.3.1 RAG技术演进

**1. 检索技术发展**
- **多模态检索**：文本、图像、音频的统一检索
- **实时检索**：动态更新的知识库支持
- **个性化检索**：基于用户画像的定制化检索

**2. 生成技术进步**
- **更大规模模型**：参数量和能力的持续提升
- **专业化模型**：针对特定领域的优化模型
- **多语言支持**：跨语言的理解和生成能力

**3. 系统架构优化**
- **边缘计算**：本地化部署和隐私保护
- **联邦学习**：分布式的模型训练和更新
- **自适应系统**：基于反馈的自动优化

#### 11.3.2 产业应用前景

**1. 垂直领域深化**
- 医疗健康、金融服务、法律咨询等专业领域
- 行业特定的知识图谱和推理能力
- 监管合规和安全性要求的满足

**2. 技术融合创新**
- RAG + 知识图谱的深度融合
- RAG + 工作流自动化的集成
- RAG + 多模态AI的协同

**3. 商业模式演进**
- SaaS化的RAG服务平台
- API经济下的能力开放
- 生态系统的构建和运营

### 11.4 未来发展建议

#### 11.4.1 技术路线建议

**1. 短期重点**
- 完善基础功能，提升系统稳定性
- 优化性能，改善用户体验
- 建立完整的评估和监控体系

**2. 中期发展**
- 引入先进的检索和生成技术
- 扩展多模态和多语言支持
- 构建智能化的运维和优化能力

**3. 长期愿景**
- 实现自适应和自进化的AI系统
- 构建完整的AI应用生态
- 推动RAG技术的标准化和产业化

#### 11.4.2 学习发展路径

**1. 基础能力建设**
- 深入理解RAG的核心原理
- 掌握主流技术栈的使用
- 培养系统设计和架构能力

**2. 实践经验积累**
- 参与开源项目的贡献
- 在实际项目中应用RAG技术
- 关注最新的研究进展和技术趋势

**3. 专业化发展**
- 选择特定领域进行深度专研
- 培养跨学科的综合能力
- 建立技术影响力和行业声誉

### 11.5 结语

RAG技术作为连接大语言模型与外部知识的重要桥梁，正在重塑我们与信息交互的方式。本文档通过dotOCR RAG系统的完整技术解析，为RAG初学者提供了一个系统性的学习参考和实践指南。

技术的发展永无止境，RAG领域也在快速演进。希望读者能够在理解现有技术的基础上，保持对新技术的敏感性和学习热情，在实践中不断探索和创新，为RAG技术的发展贡献自己的力量。

无论是作为技术学习的起点，还是作为项目实施的参考，本文档都力求为读者提供最大的价值。技术的魅力在于其无限的可能性，而RAG技术正是这种可能性的完美体现。让我们一起在这个充满机遇的技术领域中，探索更广阔的未来。

---

**文档完成**

> 本技术详解文档全面覆盖了dotOCR RAG系统的设计理念、技术实现、性能优化、评估改进等各个方面，为RAG初学者提供了完整的学习路径和实践指南。希望能够帮助读者深入理解RAG技术，并在实际项目中成功应用。