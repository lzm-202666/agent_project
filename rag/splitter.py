from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(docs):
    """把文档切成小块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ 切块完成，共{len(chunks)}块")
    return chunks
