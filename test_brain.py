from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Connect to the same "Brain" we just built
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory="./energy_db", embedding_function=embeddings)

# 2. Ask a question
query = "What is the MAPE score of the energy model?"

# 3. Search the database
# 'k=1' means find the single best matching piece of info
results = vector_db.similarity_search(query, k=1)

print("\n--- AI SEARCH RESULT ---")
print(results[0].page_content)
print("------------------------\n")
