from langchain_zhipuai import ZhipuAIEmbeddings
from langchain_community.vectorstores import Chroma
import os

CHROMA_PATH = "vectorstore"

def build_vectorstore(chunks):
    embeddings = ZhipuAIEmbeddings(
        api_key=os.getenv("ZHIPU_API_KEY")
    )
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print("✅ 向量数据库构建完成")
    return vectorstore

def load_vectorstore():
    embeddings = ZhipuAIEmbeddings(
        api_key=os.getenv("ZHIPU_API_KEY")
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    return vectorstore

def retrieve(query: str, vectorstore, k=4):
    results = vectorstore.similarity_search(query, k=k)
    return results
