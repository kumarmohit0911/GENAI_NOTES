from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
import torch
import streamlit as st
from langchain_core.prompts import PromptTemplate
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

# designing the prompt template
template= PromptTemplate(
	template ="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
1. Mathematical Details:
   - Include relevant mathematical equations if present in the paper.
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
2. Analogies:
   - Use relatable analogies to simplify complex ideas.
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables = ['paper_input','style_input','length_input'],
validate_template = True # to check if all the imput vars are given or not
)

#fill the placeholders or input variables
prompt = template.invoke({
	'paper_input' : paper_input,
	'style_input' :style_input,
	'length_input' :length_input
})


if st.button('Summarize'):
	result = model.invoke(prompt)
	st.write(result.content)
