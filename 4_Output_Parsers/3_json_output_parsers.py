# This pasers works when user want json output
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

parser=JsonOutputParser()

# while making the prompt we will provide the additional information that what kind of output you want to get from the LLM --> get_format_instructions()    will help in that 
template= PromptTemplate(
    template="Give me the name, age and city of a fictional person. \n {format_instruction}",
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()}
    )

# format() → Formats the prompt and returns a normal Python string.
# invoke() → Executes the prompt template with the provided inputs and returns a LangChain PromptValue object, which can be passed directly to an LLM.
# This is the non chaining way
prompt=template.format()

result=model.invoke(prompt)
# print(result)

final_result=parser.parse(result.content)

print(final_result)
print(type(final_result))