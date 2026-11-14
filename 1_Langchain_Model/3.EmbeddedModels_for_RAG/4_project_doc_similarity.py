from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large',dimensions=300)


doc=["Delhi is the capital of india",
          "China is the neighbor country of india",
          "I am virat kohli a cricketer of india",
          "Russia is the largest country in the world",
          "The geo-politics of india is extreamly strong"]

query="tell me about india"

# generating enbeddings of docs and query
doc_embeddings = embedding.embed_documents(doc)
query_embeddings= embedding.embed_query(query)


score = cosine_similarity([query_embeddings],doc_embeddings)[0]

index, score =sorted(list(enumerate(score)),key=lambda x:x[1])[-1]

print(query)
print(doc[index])
print("Similarity score is: ",score)

