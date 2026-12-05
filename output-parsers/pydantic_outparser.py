from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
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

class Person(BaseModel):

	name:str = Field(description = "Name of the Person")
	age:int = Field(gt = 18, description = "age of the person")
	city:str = Field(description = "name of the city the person belongs to")

parser =  PydanticOutputParser(pydantic_object = Person)

template = PromptTemplate(
	template = 'Generate the name, age and city if a fictional {place} \n {format_instruction}',
	input_variable = ['Place'],
	partial_variable = {'format_instructions': parser.get_format_instructions()}

)

prompt = template.invoke({'place': 'indian'})
result = model.invoke(prompt)
final_result = parser.parse(result.content)
print(final_result)

