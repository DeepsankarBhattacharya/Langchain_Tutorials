# This code is for multiple sentence/doc embedding
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large',dimensions=32)

documents=["Delhi is the capital of india",
          "China is the neighbor country of india",
          "I am virat kohli a cricketer of india"]

result= embedding.embed_documents(documents)
print(str(result))