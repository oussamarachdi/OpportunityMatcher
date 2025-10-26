import json
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

def embed_opportunities():
    try:
        # Open and read the JSON file
        with open("data/opportunities.json", encoding="utf-8") as f:
            data = json.load(f)
            # Debug: Print the type and first few items safely
            print(f"Data type: {type(data)}")
            if isinstance(data, dict) and "data" in data and isinstance(data["data"], dict) and "opportunities" in data["data"] and isinstance(data["data"]["opportunities"], dict) and "data" in data["data"]["opportunities"]:
                opportunities = data["data"]["opportunities"]["data"]
                print(f"Raw data (first 2 items): {opportunities[:2]}...")
            elif isinstance(data, list):
                opportunities = data
                print(f"Raw data (first 2 items): {data[:2]}...")
            else:
                print(f"Raw data: {data}")
                raise ValueError("Unexpected JSON structure. Expected a list or a dictionary with 'data' -> 'opportunities' -> 'data' structure.")

        # Verify data is a list and extract texts and ids
        if not isinstance(opportunities, list):
            raise ValueError("Expected a list of opportunity objects in opportunities.json or under 'data' -> 'opportunities' -> 'data' key.")
        
        texts = [f"{o['title']} - {o['description']}" for o in opportunities]
        ids = [str(o["id"]) for o in opportunities]

        # Use Hugging Face embeddings
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Create and persist the Chroma vector store
        vectordb = Chroma.from_texts(
            texts=texts,
            ids=ids,
            embedding=embeddings,
            persist_directory="data/chroma"
        )
        vectordb.persist()
        print("✅ Opportunities embedded and stored in Chroma.")
    
    except FileNotFoundError:
        print("Error: 'data/opportunities.json' not found. Please create the file with opportunity data.")
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in 'data/opportunities.json'. Details: {e}")
    except KeyError as e:
        print(f"Error: Missing key '{e}' in one or more opportunity objects. Check the JSON structure. Data sample: {opportunities[:2] if isinstance(opportunities, list) else opportunities}")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    embed_opportunities()