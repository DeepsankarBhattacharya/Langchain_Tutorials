# This is one of the most outdated code, please do use chatmodels
# LLMs takes strings as input and return string as output
from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm=OpenAI(model='gpt-3.5-turbo-instruct')
response = llm.invoke("what is the capital of india")
print(response)