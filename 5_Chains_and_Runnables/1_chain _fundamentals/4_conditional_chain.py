# Application
# user will give the feedback --> Analyze --> sentiment(positive/negative) --> reply as per the feedback 

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
# Needed  RunnableParallel--> for for parallel chain , RunnableBranch--> for conditional chain 
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda   
# to make only positive and negative output will use pydantic output parser
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0,
    #max_completion_tokens= 500
)

parser2=StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive','negative']=Field(description="Give the sentiment of the feedback")

parser1=PydanticOutputParser(pydantic_object=Feedback)

prompt1=PromptTemplate(
    template="Classify the sentiment of the following feedback text into  positive or negative \n {feedback} \n {format_instruction}",
    input_variables=["feedback"],
    partial_variables={'format_instruction':parser1.get_format_instructions()}
)
# for positive feedback
prompt2=PromptTemplate(
    template="Write an appropriate response to this positive \n {feedback}",
    input_variables=["feedback"]
)
# for negative feedback
prompt3=PromptTemplate(
    template="Write an appropriate response to this negative \n {feedback}",
    input_variables=["feedback"]
)

feedback1="""I’ve been using the iPhone 17 Pro for a month now, and it easily handles everything I throw at it. The A19 Pro chip makes multitasking and heavy apps feel completely effortless, and the new vapor chamber cooling keeps the phone noticeably cooler than older models. The battery life easily gets me through a full day of heavy usage with charge to spare, and the triple 48MP camera system—especially the upgraded 18MP front camera that lets me take landscape selfies without rotating the phone—is a huge step up for daily photos and videos. Plus, the 3,000-nit display is super crisp and easy to read even under harsh midday sun."""

feedback2="""After a month with the iPhone 17 Pro, my biggest frustration is the durability of the new aluminum unibody. Unlike the older titanium models, the soft aluminum frame and the edges around the raised camera plateau pick up micro-scratches and scuffs very easily, making a protective case mandatory. The phone also feels a bit thicker and heavier in the pocket compared to previous generations. On the software side, I’ve noticed occasional UI stutters and app glitches, and the device still warms up quite a bit when shooting high-resolution ProRes video."""

classifier_chain = prompt1 | model | parser1

# conditinal chain 
branch_chain=RunnableBranch(
    # (condition, if true the execute this chain)
    (lambda x:x.sentiment=='positive', prompt2 | model | parser2),
    (lambda x:x.sentiment=='negative', prompt3 | model | parser2),
    RunnableLambda(lambda x:"could not find sentiment")
)

final_chain = classifier_chain | branch_chain

result = final_chain.invoke({'feedback':feedback2})

print (result)

# To print the chain 
final_chain.get_graph().print_ascii()

#output:
#    +-------------+      
#     | PromptInput |      
#     +-------------+      
#             *            
#             *            
#             *            
#    +----------------+    
#    | PromptTemplate |    
#    +----------------+    
#             *            
#             *            
#             *            
#      +------------+      
#      | ChatOpenAI |      
#      +------------+      
#             *            
#             *            
#             *            
# +----------------------+ 
# | PydanticOutputParser | 
# +----------------------+ 
#             *            
#             *            
#             *            
#        +--------+        
#        | Branch |        
#        +--------+        
#             *            
#             *            
#             *            
#     +--------------+     
#     | BranchOutput |     
#     +--------------+     