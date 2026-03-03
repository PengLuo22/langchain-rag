"""
向量数据库管理模块
负责文档加载、切分、向量化和存储
"""
import os
from typing import List, Dict, Any
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import config


class VectorStoreManager:
    def __init__(self):
        """初始化向量存储管理器"""
        self.embeddings = DashScopeEmbeddings(
            model=config.EMBEDDING_MODEL,
            dashscope_api_key=config.DASHSCOPE_API_KEY
        )
        self.vector_store = None

    def load_pdf(self, pdf_path: str) -> List[Any]:
        """
        加载 PDF 文档

        Args:
            pdf_path: PDF 文件路径

        Returns:
            文档列表
        """
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # 清理文档中的无用内容（广告、水印等）
        cleaned_documents = []
        noise_patterns = [
            "百度文库",
            "好好学习，天天向上",
            "wenku.baidu.com",
            "百度",
        ]

        for doc in documents:
            cleaned_content = doc.page_content
            for pattern in noise_patterns:
                cleaned_content = cleaned_content.replace(pattern, "")

            # 只保留有实际内容的文档
            if len(cleaned_content.strip()) > 20:  # 至少20个字符
                doc.page_content = cleaned_content.strip()
                cleaned_documents.append(doc)

        print(f"成功加载 PDF，共 {len(documents)} 页，清理后保留 {len(cleaned_documents)} 页有效内容")
        return cleaned_documents

    def split_documents(self, documents: List[Any]) -> List[Any]:
        """
        切分文档为小块

        Args:
            documents: 原始文档列表

        Returns:
            切分后的文档块列表
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
        )
        splits = text_splitter.split_documents(documents)
        print(f"文档切分完成，共 {len(splits)} 个文本块")
        return splits

    def create_vector_store(self, documents: List[Any]) -> FAISS:
        """
        创建向量存储

        Args:
            documents: 文档块列表

        Returns:
            FAISS 向量存储
        """
        print("正在创建向量索引...")
        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        return vector_store

    def save_vector_store(self, vector_store: FAISS, path: str):
        """
        保存向量存储到磁盘

        Args:
            vector_store: FAISS 向量存储
            path: 保存路径
        """
        vector_store.save_local(path)
        print(f"向量索引已保存到 {path}")

    def load_vector_store(self, path: str) -> FAISS:
        """
        从磁盘加载向量存储

        Args:
            path: 向量存储路径

        Returns:
            FAISS 向量存储
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"向量存储不存在: {path}")

        vector_store = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"向量索引已从 {path} 加载")
        return vector_store

    def build_from_pdf(self, pdf_path: str = None, save_path: str = None):
        """
        从 PDF 文件构建向量存储

        Args:
            pdf_path: PDF 文件路径，默认使用配置文件中的路径
            save_path: 保存路径，默认使用配置文件中的路径
        """
        pdf_path = pdf_path or config.PDF_PATH
        save_path = save_path or config.VECTOR_STORE_PATH

        # 检查文件是否存在
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

        # 加载文档
        documents = self.load_pdf(pdf_path)

        # 切分文档
        splits = self.split_documents(documents)

        # 创建向量存储
        vector_store = self.create_vector_store(splits)

        # 保存向量存储
        self.save_vector_store(vector_store, save_path)

        return vector_store

    def initialize(self):
        """初始化向量存储，优先加载已存在的索引"""
        save_path = config.VECTOR_STORE_PATH

        if os.path.exists(save_path):
            print("检测到已存在的向量索引，正在加载...")
            self.vector_store = self.load_vector_store(save_path)
        else:
            print("未检测到向量索引，正在从 PDF 构建...")
            self.vector_store = self.build_from_pdf()

        return self.vector_store

    def similarity_search(self, query: str, k: int = None) -> List[Dict[str, Any]]:
        """
        相似度搜索

        Args:
            query: 查询文本
            k: 返回结果数量，默认使用配置中的 TOP_K

        Returns:
            相关文档块列表，包含内容、来源和页码
        """
        if self.vector_store is None:
            raise RuntimeError("向量存储未初始化，请先调用 initialize()")

        k = k or config.TOP_K
        results = self.vector_store.similarity_search(query, k=k)

        # 格式化结果
        formatted_results = []
        for doc in results:
            formatted_results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", 0)
            })

        return formatted_results


# 单例模式
_vector_manager = None


def get_vector_manager() -> VectorStoreManager:
    """获取向量存储管理器单例"""
    global _vector_manager
    if _vector_manager is None:
        _vector_manager = VectorStoreManager()
    return _vector_manager
