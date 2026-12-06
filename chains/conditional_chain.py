from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda

load_dotenv()

model = ChatOpenAI()
text_parser = StrOutputParser()


class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="The sentiment of the feedback"
    )


feedback_parser = PydanticOutputParser(pydantic_object=Feedback)

classify_prompt = PromptTemplate(
    template="""Classify the sentiment of this feedback as positive or negative.
Feedback: {feedback}

{format_instructions}""",
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": feedback_parser.get_format_instructions()
    },
)

classification_chain = classify_prompt | model | feedback_parser

positive_prompt = PromptTemplate.from_template(
    "Write a warm, brief reply to this positive feedback:\n{feedback}"
)

negative_prompt = PromptTemplate.from_template(
    "Write an empathetic, helpful reply to this negative feedback:\n{feedback}"
)

# Keep the original feedback alongside the classifier's result.
prepare_branch_input = RunnableParallel(
    feedback=RunnableLambda(lambda x: x["feedback"]),
    classification=classification_chain,
)

chain = prepare_branch_input | RunnableBranch(
    (
        lambda x: x["classification"].sentiment == "positive",
        positive_prompt | model | text_parser,
    ),
    (
        lambda x: x["classification"].sentiment == "negative",
        negative_prompt | model | text_parser,
    ),
    RunnableLambda(lambda x: "I couldn't determine the feedback sentiment."),
)

result = chain.invoke({"feedback": "The support team was quick and helpful."})
print(result)
