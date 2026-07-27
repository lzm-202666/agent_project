import os
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage,HumanMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from rag import load_documents
from rag import split_documents
from rag import build_vectorstore,load_vectorstore,retrieve
from config import DEEPSEEK_API_KEY,CHROMA_PATH,DOCS_PATH

#创建大模型实例化对象
llm = ChatOpenAI(
    model = "deepseek-v4-pro",
    api_key = DEEPSEEK_API_KEY,
    base_url = "https://api.deepseek.com",
)

#确定是否是第一次构建向量数据库
if os.path.exists(CHROMA_PATH):
    vectorstore = load_vectorstore()
else:
    docs = load_documents(DOCS_PATH)
    chunks = split_documents(docs)
    vectorstore = build_vectorstore(chunks)

#定义专家函数所用的检索工具
@tool
def rag_search(query) -> str:
    """从知识库中检索与问题相关的内容"""
    results = retrieve(query,vectorstore)
    output = []
    for doc in results:
        source = doc.metadata.get("source","未知文件")
        page = doc.metadata.get("page","?")
        output.append(f"[来源：{source} 第{page}页]\n{doc.page_content}")
    return "\n\n".join(output)

#创建工具列表
tools = [rag_search]
rag_tool_node = ToolNode(tools)


#state是一个字典是{"messages":[SystemMessage(content=""),HumanMessge(content="")...],
#                 "next_speaker"=next_speaker}
#定义一个图状态继承MessagesState 图状态=数据存储模板
class AgentState(MessagesState):
    next_speaker: str

#定义专家函数
def rag_expert(state:AgentState):
    prompt = """你是知识检索专家。
    工作规则:
    1. 如果还没有检索过,调用rag_search工具检索相关内容
    2. 如果已有检索结果且内容相关，直接根据结果回答，最后一行加上：（任务已完成）
    3. 如果检索结果与问题完全无关或为空，最后一行加上：（文档无相关内容）
    """
    messages = [SystemMessage(content=prompt)] + state["messages"]
    response = llm.bind_tools(tools).invoke(messages)
    return {"messages":[response]}

#定义专家函数的路由函数
def rag_should_continue(state:AgentState) -> str:
    last_msg = state["messages"][-1]
    if hasattr(last_msg,"tool_calls") and last_msg.tool_calls:
        return "rag_tools"
    return "supervisor"

#本地测试代码，导入时自动跳过
if __name__ == "__main__":
    res = rag_search.invoke({"query":"这份文档里自动驾驶相关模块分为哪几部分"})
    print("检索结果：",res)

    test_state = {
        "messages":[HumanMessage(content="文档相关问题")],"next_speaker":""
    }
    out_put = rag_expert(test_state)
    print("专家输出：",out_put)