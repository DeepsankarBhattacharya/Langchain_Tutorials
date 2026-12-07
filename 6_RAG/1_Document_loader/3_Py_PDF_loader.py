# PyPDFLoader --> When mostly we have textual data in the pdf. It will fail if this contains image text.
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("Structurd Output in Langchain.pdf")

docs=loader.load()

print(docs[1].page_content)

print(len(docs))