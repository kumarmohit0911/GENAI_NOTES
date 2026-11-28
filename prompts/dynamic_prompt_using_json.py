from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
import torch
import streamlit as st
from langchain_core.prompts import PromptTemplate,load_prompt
load_dotenv()

llm = HuggingFacePipeline.from_model_id(
	model_id = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
	task ='text-generation',
	model_kwargs={"torch_dtype": torch.float32},
	pipeline_kwargs = {"max_new_tokens": 128,
					"return_full_text": False
					},
)

model = ChatHuggingFace(llm=llm)

st.header('Research Tool')

paper_input = st.selectbox( "Select Research Paper Name",["Attention is all you need",
"Bert: Pre-training of Deep Bidirectional Transformers", "GPT-3 : Language Models are Few-Shot Learners"])

style_input = st.selectbox(" Select Explanation Style",["Beginner-Friendly", "Technical",
"code-oriented","Mathematical"])

length_input = st.selectbox("Select Explanation Length", ["Short (1-2 paragraph)", "Medium(3-5 paragraph)", "Long (detailed explanation)"])

#loading prompt using the json file
template = load_prompt('template.json')

#fill the placeholders or input variables
prompt = template.invoke({
	'paper_input' : paper_input,
	'style_input' :style_input,
	'length_input' :length_input
})


if st.button('Summarize'):
	result = model.invoke(prompt)
	st.write(result.content)
