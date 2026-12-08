from langchain_community.document_loader import CSVLoader 
laoder = CSVLoader(file_path = 'result.csv')
docs = loader.load()
print(len(docs)
print(docs[1])
