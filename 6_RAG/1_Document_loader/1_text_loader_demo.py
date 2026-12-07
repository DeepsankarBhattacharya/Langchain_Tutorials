from langchain_community.document_loaders import TextLoader

loader = TextLoader('cricket.txt', encoding='utf-8')  # encoding format is this if it contains special charecter

docs=loader.load()

print(docs)
print(type(docs))   # <class 'list'>  (for all the document loader this is same)
print(len(docs))    # 1 
print(type(docs[0]))  # <class 'langchain_core.documents.base.Document'>

