from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
import os

from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")
model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0,
    #max_completion_tokens= 500
)

url='https://www.flipkart.com/decent-home-cotton-single-flat-144-tc-striped-1-bedsheet-2-pillow-covers/p/itm0fd9288553d8d?pid=BDSHSTQ9NCGZVKTU&lid=LSTBDSHSTQ9NCGZVKTULQSPKR&marketplace=FLIPKART&store=jra%2Fknw%2Fqcw&srno=b_1_1&otracker=browse&fm=neo%2Fmerchandising&iid=0d843bf3-c6c1-4134-80b8-0d9e16f7adc5.BDSHSTQ9NCGZVKTU.SEARCH&ppt=browse&ppn=browse&ssid=w9u76p6vsg0000001796666563663&ov_redirect=true&ov_redirect=true'

loader = WebBaseLoader(url)
docs=loader.load()

parser=StrOutputParser()

prompt=PromptTemplate(
    template="Answer the following questions \n {question} from the text \n {text}",
    input_variables=["question","text"]
)

chain= prompt | model | parser

result=chain.invoke({"question":"what is the price of the product?", "text":docs[0].page_content})

print(result)