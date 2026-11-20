# String output parsers are generally works with chains 
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

# 1st prompt --> detailed report
template1=PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=['topic']
    )
# 2nd prompt --> 5 lines summary 
template2=PromptTemplate(
    template="Write a 5 lines summary on the following text. /n {text}",
    input_variables=['text']
    )

# creating parsers and chaining
parser= StrOutputParser()
chain = template1 | model | parser | template2 | model | parser

result=chain.invoke({'topic':"Cosmic theory of universe'"})

print(result)


