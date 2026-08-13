import chromadb

# 1. Connect to the database folder
client = chromadb.PersistentClient(path="./chroma_data")
collection = client.get_collection(name="safechat_history")

print(f"Total documents inside ChromaDB: {collection.count()}\n")

# 2. Fetch the latest 5 items injected into the database
print("--- Peeking at 5 items inside the Database ---")
results = collection.get(limit=5)

for i in range(len(results["ids"])):
    print(f"ID: {results['ids'][i]}")
    print(f"Text: {results['documents'][i]}")
    print(f"Metadata (Label): {results['metadatas'][i]}")
    print("-" * 40)
