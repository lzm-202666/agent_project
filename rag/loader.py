from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
import os

def load_documents(file_path: str):
    """加载文档，支持PDF和Word"""
    ext = os.path.splitext(file_path)[-1].lower()
    
    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"不支持的文件格式：{ext}")
    
    docs = loader.load()
    print(f"✅ 加载完成，共{len(docs)}页")
    return docs
