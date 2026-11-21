# We want to make this sequence:
# User will give the detailed text --> LLm generated notes and LLm generated Quiz --> combine and show to user 

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
# Needed for parallel chain 
from langchain_core.runnables import RunnableParallel   

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0,
    #max_completion_tokens= 500
)

parser=StrOutputParser()

prompt1=PromptTemplate(
    template="Generate short and simple notes from the following \n {text}",
    input_variables=["text"]
    )
prompt2=PromptTemplate(
    template="Generate 5 short question answer from the following \n {text}",
    input_variables=["text"]
    )
prompt3=PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n notes --> {notes} and quiz --> {quiz}",
    input_variables=["notes","quiz"]
    )

parallel_chain=RunnableParallel({
   "notes": prompt1 | model | parser,
   "quiz": prompt2 | model | parser,
})

merge_chain = prompt3 | model | parser

chain  = parallel_chain | merge_chain

text="""Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:
Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64."""

result=chain.invoke({'text':text})

print(result)

# To print the chain 
chain.get_graph().print_ascii()



# Output:


#             +---------------------------+            
#             | Parallel<notes,quiz>Input |            
#             +---------------------------+            
#                  **               **                 
#               ***                   ***              
#             **                         **            
# +----------------+                +----------------+ 
# | PromptTemplate |                | PromptTemplate | 
# +----------------+                +----------------+ 
#           *                               *          
#           *                               *          
#           *                               *          
#   +------------+                    +------------+   
#   | ChatOpenAI |                    | ChatOpenAI |   
#   +------------+                    +------------+   
#           *                               *          
#           *                               *          
#           *                               *          
# +-----------------+              +-----------------+ 
# | StrOutputParser |              | StrOutputParser | 
# +-----------------+              +-----------------+ 
#                  **               **                 
#                    ***         ***                   
#                       **     **                      
#            +----------------------------+            
#            | Parallel<notes,quiz>Output |            
#            +----------------------------+            
#                           *                          
#                           *                          
#                           *                          
#                  +----------------+                  
#                  | PromptTemplate |                  
#                  +----------------+                  
#                           *                          
#                           *                          
#                           *                          
#                    +------------+                    
#                    | ChatOpenAI |                    
#                    +------------+                    
#                           *                          
#                           *                          
#                           *                          
#                 +-----------------+                  
#                 | StrOutputParser |                  
#                 +-----------------+                  
#                           *                          
#                           *                          
#                           *                          
#               +-----------------------+              
#               | StrOutputParserOutput |              
#               +-----------------------+    