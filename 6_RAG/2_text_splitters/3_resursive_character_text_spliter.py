from langchain_text_splitters import RecursiveCharacterTextSplitter

text='''
My name is deepsankar.
I am 24 years old.

I live in kolkata.
How are you.
'''

splitter=RecursiveCharacterTextSplitter(
    chunk_size=12,
    chunk_overlap=0
)

chunks=splitter.split_text(text)

print(chunks)