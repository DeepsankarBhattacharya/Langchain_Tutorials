from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnableSequence,RunnablePassthrough,RunnableLambda

load_dotenv()

api_key=os.getenv("GROQ_API_KEY")

model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
    #temperature=0
)

prompt=PromptTemplate(
    template="Write a Joke of the topic {topic}",
    input_variables=["topic"]
)

def word_count(text):
    return len(text.split())

parser=StrOutputParser()

joke_generator_chain= RunnableSequence(prompt,model,parser)

parallel_chain = RunnableParallel({
    "Joke": RunnablePassthrough(),
    "word count": RunnableLambda(word_count)
})

# OR
# parallel_chain = RunnableParallel({
#     "Joke": RunnablePassthrough(),
#     "word count": RunnableLambda(lambda x: len(x.split()))
# })

final_chain = RunnableSequence(joke_generator_chain,parallel_chain)

result=final_chain.invoke({'topic':"AI"})

print(result)