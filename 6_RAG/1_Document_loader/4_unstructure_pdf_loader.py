# This will work with properly installed popper and OCR

from langchain_community.document_loaders import UnstructuredPDFLoader

loader=UnstructuredPDFLoader("Structurd Output in Langchain.pdf")

docs=loader.load()

print(docs[1].page_content)

print(len(docs))