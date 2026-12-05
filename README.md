# dotOCR RAG System

> **License / 许可:** Original code authored by bennix: **GPL-3.0-only**.
> Upstream and third-party material retain their original terms and notices.
> See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md) for the current licensing scope.


基于 [dots.ocr](https://github.com/rednote-hilab/dots.ocr) 和 Ollama deepseek-r1:1.5b 模型的智能文档问答系统。

## 🌟 功能特性

- 📄 **PDF 文档解析**: 使用 dots.ocr 进行高质量的 OCR 文本提取
- 🤖 **智能问答**: 基于 deepseek-r1:1.5b 模型的文档问答
- 🔄 **流式输出**: 实时显示模型生成的回答
- 📝 **Markdown 渲染**: 支持富文本格式显示
- 📋 **内容复制**: 一键复制对话内容
- 🔍 **向量检索**: 使用 FAISS 进行高效的语义搜索
- 🎨 **现代界面**: 基于 Streamlit 的用户友好界面

## 🏗️ 系统架构

```
dotOCRRAG/
├── backend/                 # FastAPI 后端服务
│   ├── main.py             # 主应用程序
│   ├── config.py           # 配置管理
│   ├── pdf_processor.py    # PDF 处理模块
│   ├── vector_store.py     # 向量存储模块
│   └── ollama_client.py    # Ollama 客户端
├── frontend/               # Streamlit 前端界面
│   └── app.py             # 主界面应用
├── uploads/               # 上传文件存储
├── vector_db/            # 向量数据库存储
├── static/               # 静态资源
├── requirements.txt      # Python 依赖
├── .env                 # 环境配置
└── start.py            # 启动脚本
```

## 🚀 快速开始

### 1. 环境准备

#### 安装 Ollama

```bash
# macOS
brew install ollama

# 或者从官网下载: https://ollama.ai
```

#### 启动 Ollama 服务

```bash
ollama serve
```

#### 下载 deepseek-r1:1.5b 模型

```bash
ollama pull deepseek-r1:1.5b
```

### 2. 安装项目依赖

```bash
# 克隆项目（如果需要）
git clone <your-repo-url>
cd dotOCRRAG

# 安装 Python 依赖
pip install -r requirements.txt
```

### 3. 配置环境

项目已包含默认的 `.env` 配置文件，通常无需修改。如需自定义，可编辑 `.env` 文件：

```bash
# Ollama 配置
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=deepseek-r1:1.5b

# 应用配置
APP_HOST=localhost
APP_PORT=8000
FRONTEND_PORT=8501

# 其他配置...
```

### 4. 启动系统

#### 方式一：使用启动脚本（推荐）

```bash
python start.py
```

启动脚本会自动：
- 检查 Ollama 服务状态
- 验证模型可用性
- 启动后端和前端服务
- 提供服务状态监控

#### 方式二：手动启动

**启动后端服务：**
```bash
cd backend
python -m uvicorn main:app --reload --host localhost --port 8000
```

**启动前端服务：**
```bash
cd frontend
streamlit run app.py --server.port 8501
```

### 5. 访问系统

- 🎨 **前端界面**: http://localhost:8501
- 📊 **后端 API**: http://localhost:8000
- 📚 **API 文档**: http://localhost:8000/docs

## 📖 使用指南

### 上传文档

1. 在左侧边栏的「文档管理」区域
2. 点击「选择 PDF 文件」上传文档
3. 点击「📤 上传文档」开始处理
4. 等待文档处理完成（状态显示为「✅ 已处理」）

### 智能问答

1. 在「📋 已上传文档」中选择要查询的文档范围
2. 在「💬 智能问答」区域输入问题
3. 点击「🚀 提问」获取答案
4. 系统支持流式输出，实时显示生成过程

### 内容管理

- **复制回答**: 点击每个回答下方的「📋 复制回答」按钮
- **清空对话**: 点击「🗑️ 清空对话」重置对话历史
- **导出对话**: 在右侧「📥 导出对话」区域下载 Markdown 格式的对话记录
- **删除文档**: 在文档列表中点击「🗑️」按钮删除不需要的文档

## 🔧 API 接口

### 主要端点

- `POST /upload` - 上传 PDF 文档
- `POST /query` - 文档问答（支持流式输出）
- `GET /documents` - 获取文档列表
- `DELETE /documents/{doc_id}` - 删除文档
- `GET /health` - 健康检查

### 示例请求

```python
import requests

# 上传文档
with open('document.pdf', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/upload', files=files)

# 查询文档
query_data = {
    "question": "这个文档的主要内容是什么？",
    "document_id": None,  # None 表示查询所有文档
    "stream": False
}
response = requests.post('http://localhost:8000/query', json=query_data)
```

## 🛠️ 技术栈

### 后端
- **FastAPI**: 现代、快速的 Web 框架
- **dots.ocr**: 高质量 OCR 文本提取
- **FAISS**: 高效向量相似度搜索
- **SentenceTransformers**: 文本嵌入生成
- **PyMuPDF**: PDF 处理备选方案

### 前端
- **Streamlit**: 快速构建数据应用界面
- **Requests**: HTTP 客户端
- **Markdown**: 富文本渲染

### AI 模型
- **deepseek-r1:1.5b**: 通过 Ollama 运行的本地大语言模型
- **sentence-transformers/all-MiniLM-L6-v2**: 文本嵌入模型

## 📁 目录结构详解

```
dotOCRRAG/
├── backend/
│   ├── __init__.py         # 包初始化
│   ├── main.py            # FastAPI 主应用
│   ├── config.py          # 配置管理
│   ├── pdf_processor.py   # PDF 处理逻辑
│   ├── vector_store.py    # 向量存储管理
│   └── ollama_client.py   # Ollama 模型客户端
├── frontend/
│   └── app.py            # Streamlit 前端应用
├── static/
│   ├── css/              # 样式文件
│   └── js/               # JavaScript 文件
├── uploads/              # 上传文件存储目录
├── vector_db/            # 向量数据库文件
├── requirements.txt      # Python 依赖列表
├── .env                 # 环境变量配置
├── start.py            # 系统启动脚本
└── README.md           # 项目说明文档
```

## ⚙️ 配置说明

### 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama 服务地址 |
| `OLLAMA_MODEL` | `deepseek-r1:1.5b` | 使用的语言模型 |
| `APP_HOST` | `localhost` | 应用主机地址 |
| `APP_PORT` | `8000` | 后端服务端口 |
| `FRONTEND_PORT` | `8501` | 前端服务端口 |
| `MAX_FILE_SIZE` | `52428800` | 最大文件大小 (50MB) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | 嵌入模型 |
| `CHUNK_SIZE` | `1000` | 文本分块大小 |
| `CHUNK_OVERLAP` | `200` | 分块重叠大小 |
| `TOP_K` | `5` | 检索返回的文档数量 |

## 🐛 故障排除

### 常见问题

1. **Ollama 服务未运行**
   ```bash
   # 启动 Ollama 服务
   ollama serve
   ```

2. **模型未下载**
   ```bash
   # 下载 deepseek-r1:1.5b 模型
   ollama pull deepseek-r1:1.5b
   ```

3. **依赖安装失败**
   ```bash
   # 升级 pip 并重新安装
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **端口被占用**
   - 修改 `.env` 文件中的端口配置
   - 或者终止占用端口的进程

5. **文档上传失败**
   - 检查文件大小是否超过限制 (50MB)
   - 确保文件格式为 PDF
   - 检查磁盘空间是否充足

### 日志查看

- 后端日志：在终端中查看 FastAPI 服务的输出
- 前端日志：在浏览器开发者工具中查看控制台输出

## 🤝 贡献指南

1. Fork 本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目中 bennix 原创代码采用 GPL-3.0-only - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🙏 致谢

- [dots.ocr](https://github.com/rednote-hilab/dots.ocr) - 优秀的 OCR 解决方案
- [Ollama](https://ollama.ai) - 本地大语言模型运行平台
- [FastAPI](https://fastapi.tiangolo.com) - 现代 Web 框架
- [Streamlit](https://streamlit.io) - 快速构建数据应用
- [FAISS](https://github.com/facebookresearch/faiss) - 高效向量搜索库

## 📞 支持

如果您在使用过程中遇到问题，请：

1. 查看本 README 的故障排除部分
2. 检查 [Issues](../../issues) 中是否有类似问题
3. 创建新的 Issue 描述您的问题

---

**享受智能文档问答的便利！** 🚀

## Official distribution territory and assumption of risk

**Worldwide distribution excluding the European Economic Area (EEA).** The maintainer offers this non-commercial community release outside the EEA. The maintainer distributes this release free of charge, does not display advertisements in it, and does not collect or monetize users’ personal data in connection with its distribution. The EEA comprises the Member States of the European Union, Iceland, Liechtenstein and Norway. The maintainer does not offer official installers, system images, pre-built binaries, binary updates or support to persons located in the EEA. If you are located in the EEA, please do not download these materials from the maintainer’s official distribution channels.

**Source code and future releases.** The license accompanying each version governs that version. For any future version expressly released under separate terms excluding the EEA, persons located in the EEA must not download, clone or compile the covered source code to the extent provided by those terms and permitted by applicable law. This notice preserves rights already granted, including rights under applicable open-source and third-party licenses.

**Disclaimer and user responsibility.** To the fullest extent permitted by applicable law, the software and associated materials are provided “as is,” without warranty of any kind. Users assume the risks of their own acquisition, compilation, installation and use, and are responsible for complying with laws applicable to their conduct. Back up important data, isolate experimental workflows and verify automated output. To the fullest extent permitted by law, the maintainer disclaims liability for loss of data, damage to systems or other loss arising from such use. Mandatory statutory rights and liability that cannot lawfully be excluded remain unaffected.
