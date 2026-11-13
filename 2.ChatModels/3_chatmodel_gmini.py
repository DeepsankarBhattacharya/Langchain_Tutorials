from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()

model=ChatGoogleGenerativeAI('gemini-1.5-pro')
response=model.invoke("What is the owner of Tajmalah")

print(response)
print(response.content)