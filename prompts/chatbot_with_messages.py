from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from dotenv import load_dotenv
import torch

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
	model_id = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
	task ='text-generation',
	model_kwargs={"dtype": torch.float32},
	pipeline_kwargs = {"max_new_tokens": 128,
			"return_full_text": False
			},
)

model = ChatHuggingFace(llm=llm)

chat_history = []
while True:
	user_input = input("You: ")
	if user_input == "exit":
		break
	chat_history.append(HumanMessage(content=user_input))
	result = model.invoke(chat_history)
	ai_output = result.content
	chat_history.append(AIMessage(content=ai_output))
	print(f'AI {ai_output}')

print(chat_history)
