# LangChain 本地知识库检索项目

基于 LangChain + FAISS + FastAPI 的本地知识库问答系统。

## 功能特点

- ✅ 支持上传 PDF 文档构建知识库
- ✅ 使用 FAISS 进行高效的向量检索
- ✅ 基于 LangChain 构建问答链
- ✅ 简洁的 Web 界面，支持快速提问
- ✅ 智能判断能否回答，拒绝编造

## 项目结构

```
langchain-rag/
├── config.py              # 配置文件
├── vector_store.py        # 向量数据库管理
├── api.py                 # FastAPI 后端服务
├── static/
│   └── index.html         # 前端页面
├── requirements.txt       # 依赖文件
├── .env.example           # 环境变量示例
├── *.pdf                  # 知识库文档
└── faiss_index/           # FAISS 向量索引（自动生成）
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并配置：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的 API 配置：

```env
OPENAI_API_KEY=your-api-key
OPENAI_API_BASE=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
```

### 3. 启动服务

```bash
python api.py
```

服务将在 http://localhost:8000 启动。

### 4. 访问页面

浏览器打开 http://localhost:8000 即可使用。

## API 接口

### POST /api/ask

问答接口

**请求体：**
```json
{
  "question": "客户经理的考核指标有哪些？",
  "top_k": 3
}
```

**响应：**
```json
{
  "answer": "根据考核办法...",
  "can_answer": true,
  "references": [
    {
      "content": "...",
      "source": "...",
      "page": 1
    }
  ]
}
```

### GET /api/health

健康检查接口

## 配置说明

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| CHUNK_SIZE | 文档切分块大小 | 500 |
| CHUNK_OVERLAP | 块之间重叠大小 | 50 |
| TOP_K | 检索返回的相关文档数 | 3 |
| EMBEDDING_MODEL | 嵌入模型 | text-embedding-3-small |
| LLM_MODEL | 大语言模型 | gpt-4o-mini |

## 注意事项

1. 首次运行时会自动从 PDF 文档构建向量索引，需要一些时间
2. 向量索引会保存在 `faiss_index` 目录，后续启动会直接加载
3. 如需重新构建索引，删除 `faiss_index` 目录后重启即可
4. `text-embedding-v4` 模型名称请在 `.env` 中配置为实际可用的模型名

## 技术栈

- **LangChain**: LLM 应用开发框架
- **FAISS**: Facebook 向量相似度搜索库
- **FastAPI**: 高性能 Web 框架
- **OpenAI API**: 嵌入和对话模型
