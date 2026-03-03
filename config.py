"""
配置文件 - 使用 DashScope（阿里云通义千问）
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # 基础配置
    PDF_PATH = "浦发上海浦东发展银行西安分行个金客户经理考核办法.pdf"
    VECTOR_STORE_PATH = "faiss_index"
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    TOP_K = 3  # 检索最相关的 K 个文档块

    # DashScope API 配置
    DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

    # 嵌入模型配置
    # DashScope 支持的嵌入模型：text-embedding-v1, text-embedding-v2, text-embedding-v3
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v3")

    # LLM 配置 - 使用通义千问
    # 可用模型: qwen-turbo, qwen-plus, qwen-max, qwen-max-longcontext
    LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")
    LLM_TEMPERATURE = 0

    # 回答提示词模板
    PROMPT_TEMPLATE = """你是一个专业的助手。请基于以下参考信息回答用户的问题。

参考信息：
{context}

用户问题：{question}

请遵循以下要求：
1. 如果参考信息中包含答案，请清晰、准确地回答
2. 如果参考信息不足以回答问题，请明确说明"抱歉，根据提供的参考信息，我无法回答这个问题"，不要编造答案
3. 回答时请引用参考信息中的具体内容，注明出处（文件名和页码）

回答："""

config = Config()
