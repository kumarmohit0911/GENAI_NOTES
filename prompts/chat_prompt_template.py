from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
	('system', 'you are a helpful {domain} expert'),
	('human', 'Explain in simple terms, what is  {topic}')
])

prompt = chat_template.invoke({'domain':'cricket','topic':'LBW'})

print(prompt)

#chat prompt template and prompt template have got the same work but chat prompt 
#template is used for multi term msgs, multiples msgs hote hain toh chat prompt template use hota hai
