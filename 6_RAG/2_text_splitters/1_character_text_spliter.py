from langchain_text_splitters import CharacterTextSplitter

text = '''Text is naturally organized into hierarchical units such as paragraphs, sentences, and words. We can leverage this inherent structure to inform our splitting strategy, creating split that maintain natural language flow, maintain semantic coherence within split, and adapts to varying levels of text granularity.
'''

splitter = CharacterTextSplitter(
    chunk_size=50,
    chunk_overlap=0,
    separator=''
) 

chunks = splitter.split_text(text)

print(chunks[0])

print(chunks)
