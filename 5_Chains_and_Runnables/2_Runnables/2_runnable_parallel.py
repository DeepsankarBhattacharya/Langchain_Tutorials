from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnableSequence

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

prompt1=PromptTemplate(
    template="Generate a tweet about the topic {topic}",
    input_variables=["topic"]
)

prompt2=PromptTemplate(
    template="Generate a tweet about the topic {topic}",
    input_variables=["topic"]
)

parser=StrOutputParser()

Parallel_chain = RunnableParallel({
    "tweet": RunnableSequence(prompt1,model,parser),
    "linkedin": RunnableSequence(prompt2,model,parser)
})

result=Parallel_chain.invoke({"topic":"AI"})

# print(result)

print(result['tweet'])
print(result['linkedin'])

