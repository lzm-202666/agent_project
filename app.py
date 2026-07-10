import streamlit as st

st.set_page_config(page_title="自动驾驶知识问答", layout="wide")
st.title("🚗 自动驾驶技术文档智能问答系统")
st.write("欢迎！Day 1 环境测试成功，网页跑通了！")

# 这里先放一个简单的输入框占位
user_input = st.text_input("请输入您的问题（测试用）")
if user_input:
    st.write(f"您输入了：{user_input}")