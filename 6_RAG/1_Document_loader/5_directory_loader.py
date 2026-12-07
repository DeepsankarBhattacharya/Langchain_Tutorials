from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader

loader = DirectoryLoader(
    path="directory",
    glob='*.pdf',
    loader_cls=PyPDFLoader
)

docs=loader.load()

print(len(docs))

print(docs[6].page_content)