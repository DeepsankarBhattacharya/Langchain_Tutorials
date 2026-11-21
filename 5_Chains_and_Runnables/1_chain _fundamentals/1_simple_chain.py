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
    #temperature=0,
    max_completion_tokens= 500
)

parser=StrOutputParser()

template=PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"]
    )

chain = template | model | parser

result=chain.invoke({'topic':'Rotational Motion'})

print(result)

# To print the chain 
chain.get_graph().print_ascii()