from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import torch 


load_dotenv()

llm = HuggingFacePipeline.from_model_id(
	model_id ='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
	task ='text-generation',
	model_kwargs={"dtype": torch.float32},
	pipeline_kwargs = {#"max_new_tokens": 128,
		"return_full_text": False
		},
)
model = ChatHuggingFace(llm=llm)

# 1st prompt -> detailed report
template1 = PromptTemplate(
    template = "write a detailed report on the {topic}",
    input_variables = ['topic']
)


# 2nd prompt -> summary
template2 = PromptTemplate(
    template = "write a 5 line summary on the following text. \n {text}",
    input_variables = ['text']
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)
