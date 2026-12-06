from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough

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

joke_generator_chain= RunnableSequence(prompt1,model,parser)

parallel_chain = RunnableParallel({
    "Joke": RunnablePassthrough(),
    "Explanation": RunnableSequence(prompt2,model,parser)
})

Final_chain=RunnableSequence(joke_generator_chain,parallel_chain)

result=Final_chain.invoke({"topic":"Cat"})

print(result)

Final_chain.get_graph().print_ascii()


#                   +-------------+                  
#                   | PromptInput |                  
#                   +-------------+                  
#                           *                        
#                           *                        
#                           *                        
#                 +----------------+                 
#                 | PromptTemplate |                 
#                 +----------------+                 
#                           *                        
#                           *                        
#                           *                        
#                   +------------+                   
#                   | ChatOpenAI |                   
#                   +------------+                   
#                           *                        
#                           *                        
#                           *                        
#                 +-----------------+                
#                 | StrOutputParser |                
#                 +-----------------+                
#                           *                        
#                           *                        
#                           *                        
#         +---------------------------------+        
#         | Parallel<Joke,Explanation>Input |        
#         +---------------------------------+        
#                  **              ***               
#               ***                   **             
#             **                        ***          
# +----------------+                       **        
# | PromptTemplate |                        *        
# +----------------+                        *        
#           *                               *        
#           *                               *        
#           *                               *        
#   +------------+                          *        
#   | ChatOpenAI |                          *        
#   +------------+                          *        
#           *                               *        
#           *                               *        
#           *                               *        
# +-----------------+               +-------------+  
# | StrOutputParser |               | Passthrough |  
# +-----------------+               +-------------+  
#                  **              **                
#                    ***        ***                  
#                       **    **                     
#         +----------------------------------+       
#         | Parallel<Joke,Explanation>Output |       
#         +----------------------------------+   
