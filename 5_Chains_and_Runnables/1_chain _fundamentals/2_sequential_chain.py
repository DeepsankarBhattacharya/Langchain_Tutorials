# We want to make this sequence:
# Topic --> LLM --> Detailed Report --> LLM --> Summary of the Report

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

prompt1=PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"]
    )
prompt2=PromptTemplate(
    template="Generate a 5 point summary from the following text \n {text}",
    input_variables=["text"]
    )


chain = prompt1 | model | parser | prompt2 | model | parser

result=chain.invoke({'topic':'Tom and Jerry'})

print(result)

# To print the chain 
chain.get_graph().print_ascii()

# Output:
#     +-------------+       
#      | PromptInput |       
#      +-------------+       
#             *              
#             *              
#             *              
#     +----------------+     
#     | PromptTemplate |     
#     +----------------+     
#             *              
#             *              
#             *              
#       +------------+       
#       | ChatOpenAI |       
#       +------------+       
#             *              
#             *              
#             *              
#    +-----------------+     
#    | StrOutputParser |     
#    +-----------------+     
#             *              
#             *              
#             *              
# +-----------------------+  
# | StrOutputParserOutput |  
# +-----------------------+  
#             *              
#             *              
#             *              
#     +----------------+     
#     | PromptTemplate |     
#     +----------------+     
#             *              
#             *              
#             *              
#       +------------+       
#       | ChatOpenAI |       
#       +------------+       
#             *              
#             *              
#             *              
#    +-----------------+     
#    | StrOutputParser |     
#    +-----------------+     
#             *              
#             *              
#             *              
# +-----------------------+  
# | StrOutputParserOutput |  
# +-----------------------+  