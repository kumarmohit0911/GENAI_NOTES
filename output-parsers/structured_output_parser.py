from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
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

schema = [
    ResponseSchema(name = 'fact_1', description = 'fact 1 about the topic'),
    ResponseSchema(name = 'fact_2', description = 'fact 2 about the topic'),
    ResponseSchema(name = 'fact_3', description = 'fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)


template= PromptTemplate(
    template = """
    Give 3 fact about the {topic}

    {format_instruction}
    """,
    input_variables = ['topic'],
    partial_variables = {'format_instruction': parser.get_format_instructions()}
)

prompt = template.format(topic = 'black hole')

result = model.invoke(prompt)

final_result = parser.parse(result.content)

print(final_result)

