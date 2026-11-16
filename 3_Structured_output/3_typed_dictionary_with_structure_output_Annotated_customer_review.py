from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from typing import TypedDict,Annotated

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

# schema
class Review(TypedDict):
    summary: Annotated[str,"A brief summary of the review"]
    sentiment:Annotated[str,"Return sentiment of the review, either negative, positive or neutral"]

# to know the model about the schema 
structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""The hardware is great, but the software feels bloated. There are too many pre-installed apps that I can't remove. Also, the UI loks outdated compared to other brands. Hopi for a software update to fix this""")

print(result)
print(result['sentiment'])
print(result['summary'])