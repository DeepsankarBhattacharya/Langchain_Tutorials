from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
import os

from langchain_community.document_loaders import CSVLoader

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")
model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0,
    #max_completion_tokens= 500
)

loader=CSVLoader(file_path="color_srgb.csv")
docs=loader.load()

parser=StrOutputParser()

prompt=PromptTemplate(
    template="Answer the following questions \n {question} from the text \n {text}",
    input_variables=["question","text"]
)

chain= prompt | model | parser

all_text = ""
for doc in docs:
    all_text += doc.page_content + "\n\n"

result=chain.invoke({"question":"what is the rgb of red?", "text":all_text})

print(result)