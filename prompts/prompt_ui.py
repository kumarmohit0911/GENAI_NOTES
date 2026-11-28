from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
import torch
import streamlit as st

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
	model_id = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
	task ='text-generation',
	model_kwargs={"torch_dtype": torch.float32},
	pipeline_kwargs = {"max_new_tokens": 128,
	                   "return_full_text": False
					   },
)

model = ChatHuggingFace(llm = llm)
st.header(' Research tool ')

user_input = st.text_input('enter your prompt')


if st.button('Summarize'):
	result = model.invoke(user_input)
	st.write(result.content)





