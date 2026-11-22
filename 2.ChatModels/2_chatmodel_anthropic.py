from langchain_anthropic import ChatAnthropic
from dotenc import load_dotenv

load_dotenv()

model = ChatAnthropic(model = 'claude-3-5-sonnet-20241022')

result = model.invoke("who is the president of india?")

print(result.content)

