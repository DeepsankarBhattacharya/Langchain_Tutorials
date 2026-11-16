from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage

chat_template= ChatPromptTemplate([
    ('system',"You are a helpful {domain} expert"),
    ('human',"Explain in simple terms, what is {topic}")
    # These code will not work here for chat prompt template there is other way to call messages --> mentioned upper
    # SystemMessage(content="You are a helpful {domain} expert"),
    # HumanMessage(content="Explain in simple terms, what is {topic}")
])

prompt = chat_template.invoke({'domain':'CRICKET','topic':"second innings"})

print(prompt)