from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    temperature=1.5,
    max_completion_tokens=500
)

# infinite running chat bot except user type "exit"
while True:
    user_input = input("You: ")
    if user_input =="exit" :
        break
    result = model.invoke(user_input)
    print("AI: ", result.content)

