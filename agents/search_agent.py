import os
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage,HumanMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langchain_tavily import TavilySearch
from config import DEEPSEEK_API_KEY

#定义对话大模型
llm = ChatOpenAI(
    model = "deepseek-v4-pro",
    api_key = DEEPSEEK_API_KEY,
    base_url = "https://api.deepseek.com",
)

#创建TavilySearch类实例化对象
tavily_tool = TavilySearch(
    max_results = 3,
    search_depth = "advanced",
)


#定义搜索工具
@tool
def web_search(query: str) -> str:
    """在互联网上搜索与问题相关的最新资讯"""
    results = tavily_tool.invoke(query)
    return "\n".join([r["content"] for r in results["results"]])

#创建工具列表
tools = [web_search]
search_tool_node = ToolNode(tools)

#定义一个图状态
class AgentState(MessagesState):
    next_speaker: str

#定义联网搜索专家函数
def search_expert(state: AgentState):
    prompt = """你是联网搜索专家，专注于自动驾驶领域的最新技术动态与行业资讯。
    工作规则:
    1. 如果还没有搜索过,调用web_search工具搜索相关内容
    2. 如果已有搜索结果且内容相关，直接根据网页信息作答，最后一行加上：（任务已完成）
    3. 如果搜索结果为空/全部网页内容与问题无关：作答后末尾固定输出：全网未查询到有效相关信息。
"""
    messages = [SystemMessage(content=prompt)] + state["messages"]
    response = llm.bind_tools(tools).invoke(messages)
    return {"messages":[response]}

#定义专家函数的路由函数
def search_should_continue(state: AgentState) -> str:
    las_msg = state["messages"][-1]
    if hasattr(las_msg,"tool_calls") and las_msg.tool_calls:
        return "search_tools"
    return "supervisor"

#测试本地代码，导入时自动跳过
if __name__ == "__main__":
    res = web_search.invoke({"query":"2026年最新自动驾驶国标法规有哪些更新"})
    print("联网检索结果：",res)

    test_state = {
        "messages":[HumanMessage(content="现在最新的L4级自动驾驶落地政策是什么,文档里没有相关内容，需要联网查询")],
        "next_speaker":""
        }
    out_put = search_expert(test_state)
    print("专家输出：",out_put)