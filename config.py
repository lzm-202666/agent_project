import os
from dotenv import load_dotenv

#加载.env文件所有配置
load_dotenv(override=True)

#大模型api向量化模型api联网api
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

#RAG全局通用参数
CHROMA_PATH = "vectorstore"
DOCS_PATH = "docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
BATCH_SIZE = 30
RETRIEVE_K = 4
SEARCH_MAX_RESULT = 4