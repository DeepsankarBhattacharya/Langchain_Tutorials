from langchain_core.prompts import MessagesPlaceholder,ChatPromptTemplate

#chat template
chat_template = ChatPromptTemplate([
    ("system",'You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human',"{query}")
])

#load chat history
chat_history=[]
with open('6_chat_history.txt') as f:
    chat_history.extend(f.readlines())

#print(chat_history)

#create prompt
prompt= chat_template.invoke( {'chat_history':chat_history,'query': "where is my refund" } )

print(prompt)