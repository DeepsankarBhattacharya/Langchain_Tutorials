from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

prompt1=PromptTemplate(
    template="Write a Joke of the topic {topic}",
    input_variables=["topic"]
)

prompt2=PromptTemplate(
    template="Describe the actual meaning of the joke /n {joke}",
    input_variables=["joke"]
)

parser=StrOutputParser()

chain = RunnableSequence(prompt1,model,parser,prompt2,model,parser)

result=chain.invoke({"topic":"Chicken"})

print(result)

