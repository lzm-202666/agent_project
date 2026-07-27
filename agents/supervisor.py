from langgraph.graph import StateGraph,END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from rag_agent import AgentState,rag_expert,rag_tool_node,rag_should_continue
from search_agent import search_expert,search_should_continue,search_tool_node
from config import DEEPSEEK_API_KEY

#创建llm实例对象
llm = ChatOpenAI(
    model = "deepseek-v4-pro",
    api_key = DEEPSEEK_API_KEY,
    base_url = "https://api.deepseek.com",
)

#定义主控函数
def supervisor(state: AgentState) -> str:
    msg_list = state["messages"]
    print("supervisor调试：msg_list =", msg_list)
    if not msg_list:
        return {"next_speaker":"END"}
    last_msg = msg_list[-1]
    #专家已完成任务，路由结束
    if isinstance(last_msg,AIMessage) and "任务已完成" in last_msg.content:
        return {"next_speaker":"END"}
    # 新增：rag没找到，回退到联网搜索
    if isinstance(last_msg, AIMessage) and "文档无相关内容" in last_msg.content:
        return {"next_speaker": "search_expert"}
    #第一进入，用llm确定路由
    prompt = """你是任务分发主管，负责将用户问题分配给合适的处理方式。
    规则：
    - 问题涉及文档内容、技术规范、已有资料 → 回复:rag_expert
    - 问题涉及最新资讯、实时动态、当前进展 → 回复:search_expert
    - 问题与自动驾驶无关或是闲聊           → 回复:direct_answer
    只回复以上三个词之一，不要输出其他内容。
    """
    user_question = state["messages"][0].content
    response = llm.invoke([SystemMessage(content=prompt),HumanMessage(content=user_question)])
    decision = response.content.strip()
    #无关问题直接回答"next_speaker"="END"
    if decision == "direct_answer":
        direct_prompt = "你是自动驾驶智能助手，请直接回答用户问题，简洁明确。"
        answer = llm.invoke([SystemMessage(content=direct_prompt)] + state["messages"])
        return {"messages":[answer],"next_speaker":"END"}
    return {"next_speaker":decision}

#主控路由函数
def supervisor_route(state: AgentState) -> str:
    return state["next_speaker"]

#构建图
graph = StateGraph(AgentState)
#添加边
graph.add_node("supervisor",supervisor)
graph.add_node("rag_expert",rag_expert)
graph.add_node("rag_tools",rag_tool_node)
graph.add_node("search_expert",search_expert)
graph.add_node("search_tools",search_tool_node)
#构建边入口
graph.set_entry_point("supervisor")
graph.add_conditional_edges(
    "supervisor",
    supervisor_route,
    {
        "rag_expert":     "rag_expert",
        "search_expert":  "search_expert",
        "END":            END,
    }
)
graph.add_conditional_edges(
    "rag_expert",
    rag_should_continue,
    {
       "rag_tools":"rag_tools",
       "supervisor":"supervisor",
    }
)
graph.add_edge("rag_tools","rag_expert")
graph.add_conditional_edges(
    "search_expert",
    search_should_continue,
    {
        "search_tools":"search_tools",
        "supervisor":"supervisor",
    }
)
graph.add_edge("search_tools","search_expert")

#编译
app = graph.compile()

#本地测试代码，导入时自动跳过
if __name__ =="__main__":
    test_state = {
        "messages":[HumanMessage(content="文档中自动驾驶感知模块分为哪几部分？")],
        "next_speaker":""
    }
    result = app.invoke(test_state)
    print("最终回答：",result["messages"][-1].content)
