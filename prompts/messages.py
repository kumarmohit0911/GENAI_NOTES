from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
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

chat_history = [
    SystemMessage(content = "You are a helpful assistant"),
    HumanMessage(content = "Tell me about langchain")
    
]

result = model.invoke(chat_history)

chat_history.append(AIMessage(content = result.content))

print(chat_history)