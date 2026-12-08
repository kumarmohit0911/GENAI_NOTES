import os
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()

# Create LangChain documents for IPL players

doc1 = Document(
        page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he has led the Royal Challengers Bangalore in multiple seasons.",
        metadata={"team": "Royal Challengers Bangalore"}
    )
doc2 = Document(
        page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and ability to play big innings under pressure.",
        metadata={"team": "Mumbai Indians"}
    )
doc3 = Document(
        page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and leadership are legendary.",
        metadata={"team": "Chennai Super Kings"}
    )
doc4 = Document(
        page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his yorkers and death-over expertise.",
        metadata={"team": "Mumbai Indians"}
    )
doc5 = Document(
        page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and match-winning performances make him a key player.",
        metadata={"team": "Chennai Super Kings"}
    )

docs = [doc1, doc2, doc3, doc4, doc5]

vector_store = Chroma(
	embedding_function = OpenAIEmbeddings(),
	persist_directory = 'my_chroma_db',
	collection_name = 'sample'
)

#add document

vector_store.add_documents(docs)

# view documents

print(
    vector_store.get(
        include = ["embedding","documents","metadatas"]
    )
)

#similarity search
print("\n ---Similarity Search ---")

results = vector_store.similarity_search(
    querry = "who among these are a bowler?",
    k=2
)

for result in results:
    print(result.page_content)
    print(result.metadata)

# Similarity search with scores
print("\n--- Similarity Search With Score ---")

results_with_score = vector_store.similarity_search_with_score(
    query = " who among these are bowler? ",
    k = 2
)

for doc, score in results_with_score:
    print("score: ",score)
    print(doc.page_content)

#metadata filtering
print("\n ------ Metadata Filtering -----")

filtered_results = vector_store.similarity_search(
    query = "",
    k = 5,
    filter = {"team": "chennai super king"}
)

for doc in filtered_results:
    print(doc.page_content)
    print(doc.metadata)

# update document

updated_doc1 = Document(
    page_content = "Virat Kohli, the former captain of Royal Challengers Bangalore (RCB), is renowned for his aggressive leadership and consistent batting performances. He holds the record for the most runs in IPL history, including multiple centuries in a single season. Despite RCB not winning an IPL title under his captaincy, Kohli's passion and fitness set a benchmark for the league. His ability to chase targets and anchor innings has made him one of the most dependable players in T20 cricket.",
    metadata={"team": "Royal Challengers Bangalore"}
)

# Get existing document ID

existing_data = vector_store.get(
    where = {"team": "Royal Challenger Banglore"},
    include = ["documents", "metadatas"]
)
document_id = existing_data["ids"][0]

vector_store.update_document(
    document_id= document_id,
    document = updated_doc1
)

print("\n --- Document after update ----")

print(
    vector_store.get(
        include = ["documents", "metadatas"]
    )
)

# Delete document

vector_store.delete(ids=[document_id])

print("\n---- Documents after deletion ----")

print(
    vector_store.get(
        include = ["documents","metadatas"]
    )
)






