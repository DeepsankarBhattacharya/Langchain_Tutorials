# # This is used for making conditional chian 
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough,RunnableLambda,RunnableBranch

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)


prompt1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Summarize the following text under 500 words \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

report_generation_chain = RunnableSequence(prompt1,model,parser)

# condition if the generated report is greater than 500 words then summarize, if not then leave it
branch_chain = RunnableBranch(
  (lambda x: len(x.split())>500, RunnableSequence(prompt2,model,parser)),
  RunnablePassthrough()   # this is the default chain 
)

final_chain=RunnableSequence(report_generation_chain,branch_chain)

result = final_chain.invoke({"topic":"Drinking Water"})

print(result)




