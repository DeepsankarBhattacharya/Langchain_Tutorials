from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
import os

from langchain_community.document_loaders import TextLoader

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")
model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0,
    #max_completion_tokens= 500
)

loader = TextLoader('cricket.txt', encoding='utf-8')  # encoding format is this if it contains special charecter
docs=loader.load()

parser=StrOutputParser()

prompt=PromptTemplate(
    template="Write a summary with 5 small points of text \n {text}",
    input_variables=["text"]
)

chain = prompt | model | parser

result=chain.invoke({"text":docs[0].page_content})

print("The output is:")
print(result)

