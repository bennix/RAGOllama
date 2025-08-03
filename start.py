#!/usr/bin/env python3
"""
RAG System Startup Script
启动 dotOCR RAG 系统的便捷脚本
"""

import os
import sys
import subprocess
import time
import signal
import threading
from pathlib import Path

# Add current directory to Python path
sys.path.append(str(Path(__file__).parent))

from backend.config import settings

def check_ollama():
    """检查 Ollama 服务是否运行"""
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False

def check_model():
    """检查 deepseek-r1:1.5b 模型是否可用"""
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            return 'deepseek-r1:1.5b' in result.stdout
        return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False

def install_model():
    """安装 deepseek-r1:1.5b 模型"""
    print("🔄 正在下载 deepseek-r1:1.5b 模型...")
    print("⚠️  这可能需要几分钟时间，请耐心等待...")
    
    try:
        result = subprocess.run(
            ['ollama', 'pull', 'deepseek-r1:1.5b'],
            timeout=1800  # 30 minutes timeout
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("❌ 模型下载超时")
        return False
    except FileNotFoundError:
        print("❌ 未找到 ollama 命令")
        return False

def start_backend():
    """启动后端服务"""
    print("🚀 启动后端服务...")
    
    # Change to backend directory
    backend_dir = Path(__file__).parent / 'backend'
    
    # Start FastAPI server
    cmd = [
        sys.executable, '-m', 'uvicorn',
        'main:app',
        '--host', settings.APP_HOST,
        '--port', str(settings.APP_PORT),
        '--reload'
    ]
    
    return subprocess.Popen(
        cmd,
        cwd=backend_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

def start_frontend():
    """启动前端服务"""
    print("🎨 启动前端服务...")
    
    # Change to frontend directory
    frontend_dir = Path(__file__).parent / 'frontend'
    
    # Start Streamlit app
    cmd = [
        sys.executable, '-m', 'streamlit',
        'run', 'app.py',
        '--server.port', str(settings.FRONTEND_PORT),
        '--server.address', settings.APP_HOST
    ]
    
    return subprocess.Popen(
        cmd,
        cwd=frontend_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

def wait_for_service(url, timeout=30):
    """等待服务启动"""
    import requests
    
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                return True
        except:
            pass
        time.sleep(1)
    return False

def signal_handler(signum, frame):
    """处理中断信号"""
    print("\n🛑 正在关闭服务...")
    sys.exit(0)

def main():
    """主函数"""
    print("="*60)
    print("🚀 dotOCR RAG System 启动器")
    print("="*60)
    
    # Register signal handler
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Check prerequisites
    print("🔍 检查系统环境...")
    
    # Check Ollama
    if not check_ollama():
        print("❌ Ollama 服务未运行")
        print("请先启动 Ollama 服务: ollama serve")
        return 1
    
    print("✅ Ollama 服务正常")
    
    # Check model
    if not check_model():
        print("⚠️  deepseek-r1:1.5b 模型未找到")
        response = input("是否现在下载模型? (y/N): ")
        if response.lower() in ['y', 'yes']:
            if not install_model():
                print("❌ 模型安装失败")
                return 1
            print("✅ 模型安装成功")
        else:
            print("❌ 需要 deepseek-r1:1.5b 模型才能运行")
            return 1
    else:
        print("✅ deepseek-r1:1.5b 模型可用")
    
    # Check Python dependencies
    print("📦 检查 Python 依赖...")
    try:
        import fastapi
        import streamlit
        import sentence_transformers
        import faiss
        print("✅ Python 依赖完整")
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请运行: pip install -r requirements.txt")
        return 1
    
    # Start services
    processes = []
    
    try:
        # Start backend
        backend_process = start_backend()
        processes.append(backend_process)
        
        # Wait for backend to start
        print("⏳ 等待后端服务启动...")
        backend_url = f"http://{settings.APP_HOST}:{settings.APP_PORT}/health"
        if wait_for_service(backend_url):
            print("✅ 后端服务启动成功")
        else:
            print("❌ 后端服务启动失败")
            return 1
        
        # Start frontend
        frontend_process = start_frontend()
        processes.append(frontend_process)
        
        # Wait for frontend to start
        print("⏳ 等待前端服务启动...")
        time.sleep(5)  # Streamlit needs more time to start
        
        print("\n" + "="*60)
        print("🎉 系统启动成功!")
        print("="*60)
        print(f"📊 后端 API: http://{settings.APP_HOST}:{settings.APP_PORT}")
        print(f"🎨 前端界面: http://{settings.APP_HOST}:{settings.FRONTEND_PORT}")
        print(f"📚 API 文档: http://{settings.APP_HOST}:{settings.APP_PORT}/docs")
        print("="*60)
        print("按 Ctrl+C 停止服务")
        print("="*60)
        
        # Keep the script running
        while True:
            time.sleep(1)
            
            # Check if processes are still running
            for i, process in enumerate(processes):
                if process.poll() is not None:
                    print(f"⚠️  进程 {i} 意外退出")
                    return 1
    
    except KeyboardInterrupt:
        print("\n🛑 收到中断信号")
    
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        return 1
    
    finally:
        # Clean up processes
        print("🧹 清理进程...")
        for process in processes:
            try:
                process.terminate()
                process.wait(timeout=5)
            except:
                try:
                    process.kill()
                except:
                    pass
        
        print("👋 系统已关闭")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())