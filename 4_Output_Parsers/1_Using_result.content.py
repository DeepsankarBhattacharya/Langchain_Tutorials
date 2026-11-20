# input--> LLm response --> convert it into string 
# This code use case is:
# Topic --> LLM --> [Detailed Report] --> LLM --> [5 line summary]
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate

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

# Invoking the prompts and models one by one as per the need
prompt1 = template1.invoke({'topic':'Cosmic theory of universe'})

detailed_report = model.invoke(prompt1)

prompt2 = template2.invoke({'text':detailed_report.content})

summary = model.invoke(prompt2)

print(summary.content)


