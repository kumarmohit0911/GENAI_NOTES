from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
load_dotenv()

embedding = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

document = [
    "MS Dhoni is widely regarded as one of cricket's greatest captains.",
    "Ricky Ponting led Australia to several World Cup victories.",
    "Virat Kohli is known for his aggressive batting and leadership.",
    "Kapil Dev captained India to its first Cricket World Cup win in 1983.",
    "A good cricket captain motivates the team and makes smart decisions.",
    "The Indian cricket team played a thrilling match yesterday.",
    "Delhi is the capital of India.",
    "Many people enjoy watching cricket with their friends.",
    "A captain's leadership can make a big difference in a close match.",
    "The weather was sunny and warm throughout the afternoon.",
]

vector = embedding.embed_documents(document)

text = 'best cricket captain'

vector_text = embedding.embed_query(text)

similarity = cosine_similarity([vector_text],vector)[0]
i = similarity.argmax()

print(f"the most similar word is {document[i]}")


print( similarity)

