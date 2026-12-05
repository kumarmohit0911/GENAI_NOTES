from langchain_openai import ChatOpenAI
# from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel

load_dotenv()

model1 = ChatOpenAI()

model2 = ChatOpenAI()

prompt1 = PromptTemplate(
    template='Generate short and simple notes from the following text \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate 5 short question answers from the following text \n {text}',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes -> {notes} quiz -> {quiz}',
    input_variables=['notes', 'quiz']
)

parser =  StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1| model1| parser,
    'quiz': prompt2|model2|parser
})

merge_chain = prompt3| model1| parser

chain = parallel_chain| merge_chain

text = """
Linear regression is a statistical method for modeling the relationship between an
outcome and one or more input variables. It fits a line, or a plane in multiple 
dimensions, that best predicts observed values. The model estimates coefficients by 
minimizing squared differences between predictions and actual outcomes. With one 
input, the slope estimates how much the outcome changes when that input increases by
one unit. The intercept estimates the outcome when the input is zero. Linear 
regression helps with forecasting and understanding trends. However, it assumes a 
roughly linear relationship and can have outliers. Residual checks help assess model 
fit.
"""

result = chain.invoke({'text':text})

print(result)