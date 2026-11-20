# StructuredOutputParser overcomes this disadvantage of JSONOutputParser

# StructuredOutputParser is an Output parser in langchain that helps extract structured JSON data from LLM responses based on pre defined field schemas

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

class Person(BaseModel):
    name:str=Field(description="name of that person")
    age:int=Field(gt=18,description="age of that person")
    city:str=Field(description="name of the city the person belongs to")

parser=PydanticOutputParser(pydantic_object=Person)    

template=PromptTemplate(
    template="Generate the name, age and city of a fictional {type} person \n {format_instruction}",
    input_variables=['type'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

prompt=template.invoke({'type':'indian'})

result=model.invoke(prompt)

final_result=parser.parse(result.content)

print(final_result)