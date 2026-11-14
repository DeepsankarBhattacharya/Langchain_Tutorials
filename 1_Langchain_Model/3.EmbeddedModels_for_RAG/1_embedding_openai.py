# This code is for single sentence embedding
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large',dimensions=32)

result= embedding.embed_query("China is the neighbor country of india")
print(str(result))