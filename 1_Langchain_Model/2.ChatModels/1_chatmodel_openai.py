from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model=ChatOpenAI(mmodel='gpt-4',temperature=0,max_completion_tokens=10) 
#temperature-->0 to 2
#max_completion_tokens --> how many tokens in response

result=model.invoke("what is the capital of india")

print(result)
print(result.content)