from dotenv import load_dotenv
import os
# 强制重新加载环境变量
load_dotenv(override=True)
key = os.getenv("ZHIPU_API_KEY")
print("当前程序读取到的智谱密钥：", key)