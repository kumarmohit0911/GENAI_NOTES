from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

document =  [
    "Delhi is the capital of india",
    "MSD is the best captain cricket ever had."
]
vector = embedding.embed_documents(document)

print(str(vector))