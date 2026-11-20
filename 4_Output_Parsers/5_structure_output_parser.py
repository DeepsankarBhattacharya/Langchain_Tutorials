# StructuredOutputParser overcomes this disadvantage of JSONOutputParser

# StructuredOutputParser is an Output parser in langchain that helps extract structured JSON data from LLM responses based on pre defined field schemas

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser,ResponseSchema

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

schema=[
    ResponseSchema(name='fact_1',description='Fact 1 about the topic'),
    ResponseSchema(name='fact_2',description='Fact 2 about the topic'),
    ResponseSchema(name='fact_3',description='Fact 3 about the topic')
    ]

parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(template='Give 3 facts about the {topic} \n {format_instruction}',
input_variables=['topic'],
partial_variables={'format_instruction': parser.get_format_instructions()}
)

prompt=template.invoke({'topic':'Cosine similarity'})

result=model.invoke(prompt)

final_result=parser.parse(result.content)

print(final_result)


