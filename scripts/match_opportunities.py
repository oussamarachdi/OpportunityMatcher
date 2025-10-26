from groq import Groq
from langchain_core.vectorstores import Chroma
from langchain_core.embeddings import HuggingFaceEmbeddings
import os

# --------------------------------------------------------------------------- #
# 1. Initialize Groq client and embeddings
# --------------------------------------------------------------------------- #
# Load API key from environment or .env file
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Set it in the environment or in a .env file.\n"
        "Example .env:\nGROQ_API_KEY=gsk_..."
    )

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

# Use Hugging Face embeddings (install with `pip install sentence-transformers`)
# Model: all-MiniLM-L6-v2 is lightweight and effective for text matching
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --------------------------------------------------------------------------- #
# 2. Opportunity matching function
# --------------------------------------------------------------------------- #
def match_opportunities(query_text: str) -> str:
    """
    Match opportunities based on EP data and notes provided in query_text.

    Args:
        query_text (str): Text containing EP data and notes (e.g., skills, experience).

    Returns:
        str: A bullet-point list of top 5 matched opportunities.

    Raises:
        ValueError: If query_text is empty or invalid.
        RuntimeError: If vector database or API call fails.
    """
    # Validate input
    if not query_text or not query_text.strip():
        raise ValueError("Query text (EP data and notes) cannot be empty.")

    try:
        # Load or initialize the vector database with Hugging Face embeddings
        vectordb = Chroma(persist_directory="data/chroma", embedding_function=embeddings)

        # Configure retriever to get top 5 matches
        retriever = vectordb.as_retriever(search_kwargs={"k": 5})

        # Retrieve relevant documents
        top_docs = retriever.get_relevant_documents(query_text)
        if not top_docs:
            return "No matching opportunities found."

        docs_text = "\n\n".join([doc.page_content for doc in top_docs])

        # Use Groq for matching
        prompt = f"""
        Based on the following profile and opportunities, find the best matches.

        Profile:
        {query_text}

        Opportunities:
        {docs_text}

        Respond in a concise bullet-point format listing the top opportunities.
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
        raise RuntimeError(f"Error matching opportunities: {str(e)}")

# --------------------------------------------------------------------------- #
# Example usage (uncomment to test locally)
# if __name__ == "__main__":
#     sample_query = "Experience in Python, 5 years in data analysis, strong teamwork skills"
#     try:
#         result = match_opportunities(sample_query)
#         print(result)
#     except (ValueError, RuntimeError) as e:
#         print(f"Error: {e}")