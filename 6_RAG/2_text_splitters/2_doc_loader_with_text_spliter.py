from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter

loader=PyPDFLoader("Structurd Output in Langchain.pdf")
docs=loader.load()

splitter=CharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    separator=''
)

chunk=splitter.split_documents(docs)

print(chunk[0].page_content)

# print(chunk)