# This will locally download the embedding model and process it accordingly
from langchain_huggingface import HuggingFaceEmbeddings

embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

text = "India is our motherland"

# This is multiple doc 
# doc=["Delhi is the capital of india",
#           "China is the neighbor country of india",
#           "I am virat kohli a cricketer of india"]

vector = embedding.embed_query(text)

#vector = embedding.embed_documents(doc)

print(str(vector))
