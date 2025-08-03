import streamlit as st
import requests
import json
import time
from typing import Dict, Any, List
import os
import sys
from datetime import datetime
import asyncio
import httpx
from io import StringIO

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))
from config import settings

# Page configuration
st.set_page_config(
    page_title="dotOCR RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}

.upload-section {
    background-color: #f0f2f6;
    padding: 1.5rem;
    border-radius: 10px;
    margin-bottom: 2rem;
}

.chat-message {
    padding: 1rem;
    border-radius: 10px;
    margin-bottom: 1rem;
}

.user-message {
    background-color: #e3f2fd;
    border-left: 4px solid #2196f3;
}

.assistant-message {
    background-color: #f3e5f5;
    border-left: 4px solid #9c27b0;
}

.document-card {
    background-color: #ffffff;
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid #e0e0e0;
    margin-bottom: 0.5rem;
}

.status-success {
    color: #4caf50;
    font-weight: bold;
}

.status-processing {
    color: #ff9800;
    font-weight: bold;
}

.status-error {
    color: #f44336;
    font-weight: bold;
}

.copy-button {
    background-color: #2196f3;
    color: white;
    border: none;
    padding: 0.5rem 1rem;
    border-radius: 5px;
    cursor: pointer;
    margin-top: 1rem;
}

.copy-button:hover {
    background-color: #1976d2;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'selected_document' not in st.session_state:
    st.session_state.selected_document = None
if 'api_base_url' not in st.session_state:
    st.session_state.api_base_url = f"http://localhost:{settings.APP_PORT}"

def get_api_url(endpoint: str) -> str:
    """Get full API URL for an endpoint"""
    return f"{st.session_state.api_base_url}{endpoint}"

def check_api_health() -> bool:
    """Check if the backend API is running"""
    try:
        response = requests.get(get_api_url("/health"), timeout=5)
        return response.status_code == 200
    except:
        return False

def upload_document(file) -> Dict[str, Any]:
    """Upload a document to the backend"""
    try:
        files = {"file": (file.name, file.getvalue(), "application/pdf")}
        response = requests.post(get_api_url("/upload"), files=files)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"上传失败: {str(e)}")
        return None

def get_documents() -> List[Dict[str, Any]]:
    """Get list of uploaded documents"""
    try:
        response = requests.get(get_api_url("/documents"))
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"获取文档列表失败: {str(e)}")
        return []

def delete_document(doc_id: str) -> bool:
    """Delete a document"""
    try:
        response = requests.delete(get_api_url(f"/documents/{doc_id}"))
        response.raise_for_status()
        return True
    except Exception as e:
        st.error(f"删除文档失败: {str(e)}")
        return False

def query_documents(question: str, document_id: str = None, stream: bool = True) -> str:
    """Query documents with streaming support"""
    payload = {
        "question": question,
        "document_id": document_id,
        "stream": stream,
        "max_tokens": 2048
    }
    
    try:
        if stream:
            return stream_query(payload)
        else:
            response = requests.post(get_api_url("/query"), json=payload)
            response.raise_for_status()
            return response.json().get('answer', '')
    except Exception as e:
        return f"查询失败: {str(e)}"

def stream_query(payload: Dict[str, Any]) -> str:
    """Handle streaming query response"""
    try:
        with requests.post(
            get_api_url("/query"),
            json=payload,
            stream=True
        ) as response:
            response.raise_for_status()
            
            full_response = ""
            response_container = st.empty()
            
            for chunk in response.iter_content(chunk_size=1024, decode_unicode=True):
                if chunk:
                    full_response += chunk
                    response_container.markdown(full_response)
            
            return full_response
    except Exception as e:
        return f"流式查询失败: {str(e)}"

def copy_to_clipboard(text: str):
    """Add copy to clipboard functionality"""
    st.markdown(f"""
    <script>
    function copyToClipboard() {{
        navigator.clipboard.writeText(`{text}`);
        alert('内容已复制到剪贴板!');
    }}
    </script>
    <button class="copy-button" onclick="copyToClipboard()">📋 复制内容</button>
    """, unsafe_allow_html=True)

def main():
    """Main application"""
    # Header
    st.markdown('<h1 class="main-header">📚 dotOCR RAG System</h1>', unsafe_allow_html=True)
    st.markdown("基于 dots.ocr 和 Ollama deepseek-r1:1.5b 的智能文档问答系统")
    
    # Check API health
    if not check_api_health():
        st.error("⚠️ 后端服务未运行，请先启动后端服务")
        st.code("cd backend && python -m uvicorn main:app --reload")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("📁 文档管理")
        
        # Upload section
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("上传 PDF 文档")
        uploaded_file = st.file_uploader(
            "选择 PDF 文件",
            type=['pdf'],
            help="支持最大 50MB 的 PDF 文件"
        )
        
        if uploaded_file is not None:
            if st.button("📤 上传文档", type="primary"):
                with st.spinner("正在上传和处理文档..."):
                    result = upload_document(uploaded_file)
                    if result:
                        st.success(f"✅ 文档 '{result['filename']}' 上传成功!")
                        st.session_state.documents = get_documents()
                        st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Document list
        st.subheader("📋 已上传文档")
        documents = get_documents()
        st.session_state.documents = documents
        
        if documents:
            for doc in documents:
                with st.container():
                    st.markdown('<div class="document-card">', unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.write(f"**{doc['filename']}**")
                        st.caption(f"上传时间: {doc['upload_time'][:19]}")
                        
                        # Status indicator
                        status = doc.get('status', 'unknown')
                        if status == 'processed':
                            st.markdown('<span class="status-success">✅ 已处理</span>', unsafe_allow_html=True)
                        elif status == 'processing':
                            st.markdown('<span class="status-processing">⏳ 处理中</span>', unsafe_allow_html=True)
                        else:
                            st.markdown('<span class="status-error">❌ 错误</span>', unsafe_allow_html=True)
                    
                    with col2:
                        if st.button("🗑️", key=f"delete_{doc['id']}", help="删除文档"):
                            if delete_document(doc['id']):
                                st.success("文档已删除")
                                st.rerun()
                    
                    st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("暂无已上传的文档")
        
        # Document selection for querying
        st.subheader("🎯 查询范围")
        doc_options = ["所有文档"] + [doc['filename'] for doc in documents]
        selected_doc = st.selectbox(
            "选择查询的文档",
            doc_options,
            help="选择特定文档进行查询，或查询所有文档"
        )
        
        if selected_doc != "所有文档":
            # Find the document ID
            for doc in documents:
                if doc['filename'] == selected_doc:
                    st.session_state.selected_document = doc['id']
                    break
        else:
            st.session_state.selected_document = None
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 智能问答")
        
        # Chat interface
        chat_container = st.container()
        
        # Display chat history
        with chat_container:
            for i, message in enumerate(st.session_state.chat_history):
                if message['role'] == 'user':
                    st.markdown(
                        f'<div class="chat-message user-message"><strong>🧑 用户:</strong><br>{message["content"]}</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="chat-message assistant-message"><strong>🤖 助手:</strong><br>{message["content"]}</div>',
                        unsafe_allow_html=True
                    )
                    
                    # Add copy button for assistant responses
                    if st.button(f"📋 复制回答", key=f"copy_{i}"):
                        # Use st.code to display copyable text
                        st.code(message["content"], language="markdown")
        
        # Query input
        st.subheader("提出问题")
        question = st.text_area(
            "请输入您的问题:",
            height=100,
            placeholder="例如: 这个文档的主要内容是什么？"
        )
        
        col_query1, col_query2 = st.columns([1, 4])
        
        with col_query1:
            if st.button("🚀 提问", type="primary", disabled=not question.strip()):
                if question.strip():
                    # Add user message to chat history
                    st.session_state.chat_history.append({
                        'role': 'user',
                        'content': question,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    # Query the documents
                    with st.spinner("正在思考中..."):
                        answer = query_documents(
                            question,
                            st.session_state.selected_document,
                            stream=False  # Use non-streaming for better UX in this context
                        )
                    
                    # Add assistant response to chat history
                    st.session_state.chat_history.append({
                        'role': 'assistant',
                        'content': answer,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    st.rerun()
        
        with col_query2:
            if st.button("🗑️ 清空对话"):
                st.session_state.chat_history = []
                st.rerun()
    
    with col2:
        st.header("📊 系统状态")
        
        # System status
        with st.container():
            st.subheader("🔧 服务状态")
            
            # API Health
            if check_api_health():
                st.success("✅ 后端 API 正常")
            else:
                st.error("❌ 后端 API 异常")
            
            # Document count
            st.metric("📚 文档数量", len(st.session_state.documents))
            
            # Chat history count
            st.metric("💬 对话轮次", len(st.session_state.chat_history))
        
        # Settings
        st.subheader("⚙️ 设置")
        
        # API URL setting
        new_api_url = st.text_input(
            "后端 API 地址",
            value=st.session_state.api_base_url,
            help="修改后端 API 的地址"
        )
        
        if new_api_url != st.session_state.api_base_url:
            st.session_state.api_base_url = new_api_url
            st.rerun()
        
        # Export chat history
        if st.session_state.chat_history:
            st.subheader("📥 导出对话")
            
            # Convert chat history to markdown
            markdown_content = "# 对话记录\n\n"
            for message in st.session_state.chat_history:
                role = "用户" if message['role'] == 'user' else "助手"
                markdown_content += f"## {role}\n\n{message['content']}\n\n---\n\n"
            
            st.download_button(
                label="📄 下载 Markdown",
                data=markdown_content,
                file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown"
            )
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>" +
        "dotOCR RAG System - 基于 dots.ocr 和 Ollama deepseek-r1:1.5b" +
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()