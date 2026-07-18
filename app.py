import streamlit as st
from dotenv import load_dotenv
from rag.loader import load_documents
from rag.splitter import split_documents
from rag.retriever import build_vectorstore, retrieve
import os
import tempfile

#加载.env文件所有配置
load_dotenv()

st.set_page_config(page_title="自动驾驶知识问答", layout="wide")
st.title("🚗 自动驾驶技术文档智能问答系统")

# 上传文档
uploaded_file = st.file_uploader("上传文档", type=["pdf", "docx"])

if uploaded_file:
    # 保存临时文件
    with tempfile.NamedTemporaryFile(delete=False, 
         suffix=os.path.splitext(uploaded_file.name)[-1]) as f:
        f.write(uploaded_file.read())
        tmp_path = f.name
        print(f.name)
    
    with st.spinner("正在解析文档..."):
        docs = load_documents(tmp_path)
        chunks = split_documents(docs)
        vectorstore = build_vectorstore(chunks)
    st.success(f"✅ 文档上传成功！共切成{len(chunks)}块")

    # 问答
    question = st.text_input("请输入你的问题：")
    if question:
        with st.spinner("检索中..."):
            results = retrieve(question, vectorstore)
        
        st.subheader("检索结果：")
        for i, doc in enumerate(results):
            st.write(f"**片段{i+1}：**")
            st.write(doc.page_content)
            st.divider()
