from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

text='''
def add(a, b):
    return a + b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return "Error: Cannot divide by zero"
    return a / b

# Example usage
print("Addition:", add(10, 5))        
print("Multiplication:", multiply(10, 5)) 
print("Division:", divide(10, 5))       
'''

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=40,
    chunk_overlap=0
)

chunk=splitter.split_text(text)

print(chunk)