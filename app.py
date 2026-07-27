import sys
import os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'agents'))
import streamlit as st
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage
from supervisor import app

st.set_page_config(page_title="自动驾驶知识问答", layout="wide")
st.title("🚗 自动驾驶技术文档智能问答系统")

#初始化对话历史
if "history" not in st.session_state:
    st.session_state.history=[]

#展示历史对话
for msg in st.session_state.history:
    if isinstance(msg,HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg,AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

#输入框
question = st.chat_input("请输入你的问题：")
if question:
    with st.chat_message("user"):
        st.write(question)
    st.session_state.history.append(HumanMessage(content=question))

#流式输出
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        for chunk in app.stream({"messages":st.session_state.history},stream_mode="updates",):
            for node_output in chunk.values():
                if "next_speaker" in node_output:
                    next_speaker = node_output["next_speaker"]
                    if next_speaker == "rag_expert":
                        placeholder.markdown("📂正在读取本地知识库文档...")
                    elif next_speaker == "search_expert":
                        placeholder.markdown("🌐正在联网搜索外部信息...")
                    elif next_speaker == "direct_answer":
                        placeholder.markdown("💡我直接为你作答...")
                if "messages" in node_output:
                    msg_list = node_output["messages"]
                    if not msg_list:
                        continue
                    last_msg = msg_list[-1]
                    if isinstance(last_msg,ToolMessage):
                        placeholder.markdown("⌛工具获取资料中...")
                    if isinstance(last_msg,AIMessage):
                        if last_msg.tool_calls:
                            pass
                        elif last_msg.content.strip():
                            full_answer = last_msg.content.strip()
                            placeholder.markdown(full_answer)

#全部执行完毕把回答加入到会话历史
    if full_answer:
        st.session_state.history.append(AIMessage(content=full_answer))
