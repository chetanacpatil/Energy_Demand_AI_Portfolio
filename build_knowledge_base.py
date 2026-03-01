import os
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load the text facts we just wrote
loader = TextLoader("project_facts.txt")
documents = loader.load()

# 2. Setup the "Embedding Model" 
# This is a small model that turns words into numbers. 
# It runs perfectly on 8GB RAM.
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Create the ChromaDB folder
# This saves the 'brain' into a folder called 'energy_db'
vector_db = Chroma.from_documents(
    documents=documents, 
    embedding=embeddings, 
    persist_directory="./energy_db"
)

print("✅ Success! Your Knowledge Base is built in the 'energy_db' folder.")
