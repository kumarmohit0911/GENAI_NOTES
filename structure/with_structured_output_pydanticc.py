from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
import torch 
from pydantic import BaseModel, Field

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
class Review(BaseModel):

    key_themes: list[str] = Field(description = "write down all the key themes discussed in the review")
    summary: str =  Field(description="a brief suumary")
    sentiment: Literal["pos","neg"] = Field(description= "Return sentiment of the review either negative, positive or neutral")
	# sentiment: Annotated[Literal["pos","neg"], "Return sentiment of the review either negative, positive or neutral"]
    pros: Optional[list[str]] = Field (default = None, description = "write down all the pros inside a list")
    cons: Optional[list[str]] = Field (default = None, description= "write down all the cons inside a list")


structured_model = model.with_structured_output(Review)

result = structured_model.invoke("Grand Theft Auto VI launched to universal critical acclaim, earning a 99 on Metacritic and being hailed as a masterpiece that sets a new standard for open-world gaming. Critics praise its unprecedented attention to detail, immersive world simulation, and the emotional depth of protagonists Jason and Lucia. ⁠")

print(result.pros)
