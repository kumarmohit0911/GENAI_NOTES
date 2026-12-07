from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()

prompt = PromptTemplate(
    template = 'write summary for the following {topic}',
    input_variable = ['topic']
)

parser = StrOutputParser()

loader = TextLoader('leomessi.txt', encoding = 'utf-8')

docs = loader.load()

print(type(docs))

print(len(docs))

print(docs[0].page_content)

print(docs[0].metadata)

chain = prompt| model| parser

res = chain.invoke({'topic':'docs[0].page_content'})