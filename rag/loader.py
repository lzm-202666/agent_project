from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
import os

def load_documents(target_path: str):
    """加载文档，支持PDF和Word"""
    all_docs = []
    if os.path.isfile(target_path):
        ext = os.path.splitext(target_path)[1].lower()
        if ext == ".pdf":
            loader = PyMuPDFLoader(target_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(target_path)
        else:
            raise ValueError(f"不支持的文件格式：{ext}")
        all_docs = loader.load()
        return all_docs
    elif os.path.isdir(target_path):
        for name in os.listdir(target_path):
            full_path = os.path.join(target_path,name)
            if os.path.isdir(full_path):
                continue
            ext = os.path.splitext(full_path)[1].lower()
            if ext == ".pdf":
                loader = PyMuPDFLoader(full_path)
            elif ext == ".docx":
                loader = Docx2txtLoader(full_path)
            else:
                continue
            all_docs.extend(loader.load())
        return all_docs
    else:
        raise ValueError(f"不支持的文件格式：{ext}")
