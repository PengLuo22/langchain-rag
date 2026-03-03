"""
FastAPI 后端服务
提供问答 API 接口
"""
import os
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
import dashscope
from config import config
from vector_store import get_vector_manager

# 全局变量
vector_manager = None
vector_store = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global vector_manager, vector_store
    # 启动时初始化
    try:
        print("正在初始化向量存储...")
        vector_manager = get_vector_manager()
        vector_store = vector_manager.initialize()
        print("向量存储初始化完成！")
    except Exception as e:
        print(f"向量存储初始化失败: {e}")
        print("请确保：")
        print("1. PDF 文件存在")
        print("2. DASHSCOPE_API_KEY 已设置")
        print("3. 已安装所有依赖: pip install -r requirements.txt")

    yield

    # 关闭时清理
    print("应用关闭...")


# 创建 FastAPI 应用
app = FastAPI(title="知识库问答系统", version="1.0.0", lifespan=lifespan)

# 挂载静态文件目录
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# 请求/响应模型
class QuestionRequest(BaseModel):
    question: str
    top_k: Optional[int] = Query(default=3, ge=1, le=10)


class DocumentRef(BaseModel):
    content: str
    source: str
    page: int


class AnswerResponse(BaseModel):
    answer: str
    can_answer: bool
    references: List[DocumentRef]


@app.get("/", response_class=HTMLResponse)
async def root():
    """返回前端页面"""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


def format_context(documents: List[Dict[str, Any]]) -> str:
    """将检索到的文档格式化为上下文"""
    if not documents:
        return "未找到相关参考信息。"

    context_parts = []
    for i, doc in enumerate(documents, 1):
        source_name = os.path.basename(doc["source"])
        context_parts.append(
            f"[参考 {i}] 文件：{source_name}，第 {doc['page'] + 1} 页\n"
            f"内容：{doc['content']}"
        )

    return "\n\n".join(context_parts)


def generate_answer(question: str, context: str) -> tuple[str, bool]:
    """
    使用 LLM 生成答案（直接调用 DashScope API）

    Returns:
        (答案, 是否能够回答)
    """
    try:
        # 格式化提示词
        prompt_text = config.PROMPT_TEMPLATE.format(context=context, question=question)

        # 设置 API Key
        dashscope.api_key = config.DASHSCOPE_API_KEY

        # 直接调用 DashScope API
        response = dashscope.Generation.call(
            model=config.LLM_MODEL,
            prompt=prompt_text,
            temperature=config.LLM_TEMPERATURE,
            result_format='message'
        )

        # 检查响应状态
        if response.status_code == 200:
            # 获取生成的文本
            if hasattr(response, 'output') and hasattr(response.output, 'choices'):
                answer = response.output.choices[0].message.content
            elif hasattr(response, 'output'):
                answer = str(response.output)
            else:
                answer = str(response)
        else:
            answer = f"API 调用失败: {response.message}"

        # 判断是否能够回答
        cannot_answer_keywords = ["无法回答", "无法提供", "不足", "不包含", "API 调用失败"]
        can_answer = not any(keyword in answer for keyword in cannot_answer_keywords)

        return answer.strip(), can_answer

    except Exception as e:
        error_msg = f"生成答案时出错: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return error_msg, False


@app.post("/api/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    问答接口

    Args:
        request: 包含问题的问题请求

    Returns:
        答案响应，包含答案、是否能够回答、参考文档
    """
    if vector_store is None:
        raise HTTPException(
            status_code=503,
            detail="向量存储未初始化，请稍后重试"
        )

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        # 1. 向量检索相关文档
        top_k = request.top_k or config.TOP_K
        documents = vector_manager.similarity_search(request.question, k=top_k)

        if not documents:
            return AnswerResponse(
                answer="抱歉，知识库中没有找到与您的问题相关的信息。",
                can_answer=False,
                references=[]
            )

        # 2. 格式化上下文
        context = format_context(documents)

        # 3. 使用 LLM 生成答案
        answer, can_answer = generate_answer(request.question, context)

        # 4. 返回结果
        references = [
            DocumentRef(
                content=doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                source=os.path.basename(doc["source"]),
                page=doc["page"]
            )
            for doc in documents
        ]

        return AnswerResponse(
            answer=answer,
            can_answer=can_answer,
            references=references
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"处理问题时出错: {str(e)}"
        )


@app.get("/api/health")
async def health_check():
    """健康检查接口"""
    return JSONResponse({
        "status": "ok",
        "vector_store_initialized": vector_store is not None
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
