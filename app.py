import streamlit as st
from pathlib import Path
import json
import os
import importlib

try:
    from groq import Groq
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.docstore.document import Document
    st.write("Dependencies loaded successfully.")
except ImportError as e:
    st.error(f"Missing required package: {str(e)}. Please install with: `pip install groq langchain langchain-community chromadb sentence-transformers`")
    st.stop()

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

# --------------------------------------------------------------------------- #
# 1. Initialize Groq client and embeddings
# --------------------------------------------------------------------------- #
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Set it in the environment or in a .env file.\n"
        "Example .env:\nGROQ_API_KEY=gsk_..."
    )
client = Groq(api_key=GROQ_API_KEY)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --------------------------------------------------------------------------- #
# 2. Load EP profiles from a JSON file
# --------------------------------------------------------------------------- #
def load_ep_profiles():
    try:
        with open("data/eps.json", encoding="utf-8") as f:
            ep_data = json.load(f)
            print(f"Loaded {len(ep_data)} EP profiles.")
            ep_profiles = {profile["full_name"]: profile for profile in ep_data}
            return ep_profiles
    except FileNotFoundError:
        st.error("Error: 'data/eps.json' not found. Please create the file with EP data.")
        return {}
    except json.JSONDecodeError:
        st.error("Error: 'data/eps.json' contains invalid JSON. Please check the file format.")
        return {}

# --------------------------------------------------------------------------- #
# 3. Match opportunities based on notes
# --------------------------------------------------------------------------- #
def match_opportunities(query_text: str) -> str:
    try:
        persist_directory = "data/chroma"
        if not os.path.exists(persist_directory):
            st.warning("Vector database not found. Creating a sample database...")
            documents = [
                Document(page_content="Opportunity 1: Python developer, 3+ years experience"),
                Document(page_content="Opportunity 2: Data analyst, SQL and teamwork skills"),
                Document(page_content="Opportunity 3: Project manager, communication skills"),
                Document(page_content="Opportunity 4: Web developer, JavaScript expertise"),
                Document(page_content="Opportunity 5: Machine learning engineer, Python"),
            ]
            vectordb = Chroma.from_documents(documents, embeddings, persist_directory=persist_directory)
            vectordb.persist()
        else:
            vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)

        retriever = vectordb.as_retriever(search_kwargs={"k": 5})
        top_docs = retriever.invoke(query_text)  # Updated from get_relevant_documents to invoke
        if not top_docs:
            return "No matching opportunities found."

        docs_text = "\n\n".join([doc.page_content for doc in top_docs])
        prompt = f"""
        Based on the following profile and opportunities, find the best matches.

        Profile:
        {query_text}

        Opportunities:
        {docs_text}

        Respond in a concise bullet-point format listing the top 5 opportunities.
        """

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a career matching assistant."},
                {"role": "user", "content": prompt},
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            max_tokens=500,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error matching opportunities: {str(e)}"

# --------------------------------------------------------------------------- #
# 4. Page title and layout
# --------------------------------------------------------------------------- #
st.title("EP Profile Manager")

# Load EP profiles
ep_profiles = load_ep_profiles()
selected_ep = st.selectbox("Select EP Profile", options=list(ep_profiles.keys()))

# Text box for notes (now the primary input for matching)
notes = st.text_area("Notes", height=100, placeholder="Add any additional notes or details here... e.g., skills, experience, etc.")

# Automatically match opportunities when EP is selected and notes are provided
if selected_ep and notes:
    st.subheader("Matched Opportunities")
    matches = match_opportunities(notes)
    st.write(matches)

# Display EP details and notes when submitted
if st.button("Submit Profile"):
    if selected_ep:
        profile = ep_profiles[selected_ep]
        st.success("Profile submitted successfully!")
        
        # Display selected EP details and notes
        st.subheader("EP Details")
        st.write(f"**EP Name:** {selected_ep}")
        st.write(f"**Email:** {profile['email']}")
        st.write(f"**Backgrounds:** {', '.join(bg['name'] for bg in profile.get('person_profile', {}).get('backgrounds', []))}")
        st.write(f"**Selected Programmes:** {', '.join(profile.get('person_profile', {}).get('selected_programmes', []))}")
        st.subheader("Notes")
        st.write(notes if notes else "No notes provided.")
    else:
        st.warning("Please select an EP profile to proceed.")
else:
    st.info("Select an EP profile and add notes to see matched opportunities, then click 'Submit Profile' to save.")