from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from typing import TypedDict
import torch 

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
	model_id ='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
	task ='text-generation',
	model_kwargs={"dtype": torch.float32},
	pipeline_kwargs = {"max_new_tokens": 128,
		"return_full_text": False
		},
)
model = ChatHuggingFace(llm=llm)

#schema to get structured output
class Review(TypedDict):

	summary: str
	sentiment: str

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("Grand Theft Auto VI launched to universal critical acclaim, earning a 99 on Metacritic and being hailed as a masterpiece that sets a new standard for open-world gaming. Critics praise its unprecedented attention to detail, immersive world simulation, and the emotional depth of protagonists Jason and Lucia. ⁠")

print(result)