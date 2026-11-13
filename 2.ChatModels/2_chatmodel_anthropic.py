from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
load_dotenv()

model=ChatAnthropic('claude-3.5')
response=model.invoke("What is the owner of Tajmalah")

print(response)
print(response.content)