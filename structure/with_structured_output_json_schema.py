from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
import torch

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    model_kwargs={"dtype": torch.float32},
    pipeline_kwargs={
        "max_new_tokens": 128,
        "return_full_text": False
    },
)

model = ChatHuggingFace(llm=llm)

# JSON Schema for structured output
review_schema = {
    "title": "Review",
    "description": "Extract structured information from a product review",
    "type": "object",
    "properties": {
        "key_themes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Write down all the key themes discussed in the review"
        },
        "summary": {
            "type": "string",
            "description": "A brief summary of the review"
        },
        "sentiment": {
            "type": "string",
            "enum": ["pos", "neg"],
            "description": "Return sentiment of the review as positive or negative"
        },
        "pros": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Write down all the pros inside a list"
        },
        "cons": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": "Write down all the cons inside a list"
        }
    },
    "required": [
        "key_themes",
        "summary",
        "sentiment",
        "pros",
        "cons"
    ],
    "additionalProperties": False
}

structured_model = model.with_structured_output(review_schema)

result = structured_model.invoke(
    """Grand Theft Auto VI launched to universal critical acclaim,
    earning a 99 on Metacritic and being hailed as a masterpiece
    that sets a new standard for open-world gaming. Critics praise
    its unprecedented attention to detail, immersive world simulation,
    and the emotional depth of protagonists Jason and Lucia."""
)

print(result)
print(result["pros"])