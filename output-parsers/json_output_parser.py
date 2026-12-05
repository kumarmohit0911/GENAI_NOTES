from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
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

parser = JsonOutputParser()

template= PromptTemplate(
    template = """
    Generate a fictional person's details.

    Return ONLY a valid JSON object.
    Do not provide explanations, Python code, or markdown.

    Required JSON structure:
    {{
        "name": "string",
        "age": integer,
        "city": "string"
    }}

    {format_instruction}
    """,
    input_variables = [],
    partial_variables = {'format_instruction': parser.get_format_instructions()}
)

prompt = template.format()

result = model.invoke(prompt)

final_result = parser.parse(result.content)

print(final_result)

