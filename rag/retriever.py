from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_chroma import Chroma
import os
from config import ZHIPU_API_KEY,CHROMA_PATH,BATCH_SIZE,RETRIEVE_K


def build_vectorstore(chunks):
    embeddings = ZhipuAIEmbeddings(
        api_key=ZHIPU_API_KEY,model="embedding-3"
    )
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    batch_size = BATCH_SIZE
    # 按30条一批循环插入
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        valid_batch = [doc for doc in batch if doc.page_content.strip()]
        if valid_batch:
            vectorstore.add_documents(valid_batch)
    print("✅ 向量数据库构建完成")
    return vectorstore

def load_vectorstore():
    embeddings = ZhipuAIEmbeddings(
        api_key=ZHIPU_API_KEY,model="embedding-3",
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
    )
    return vectorstore

def retrieve(query: str, vectorstore, k=RETRIEVE_K):
    results = vectorstore.similarity_search(query, k=k)
    return results
