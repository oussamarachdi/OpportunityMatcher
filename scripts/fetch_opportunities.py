import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()

def fetch_opportunities(page=1, per_page=100):
    url = "https://gis-api.aiesec.org/graphql"
    query = """
    query {
      allOpportunity(per_page: %d, page: %d) {
        data {
          id
          title
          description
          skills
          location
          programme
        }
      }
    }
    """ % (per_page, page)

    token = os.getenv("EXPA_ACCESS_TOKEN")
    if not token:
        raise ValueError("❌ Missing EXPA_ACCESS_TOKEN in .env file")

    response = requests.post(
        f"{url}?access_token={token}",
        json={"query": query}
    )

    data = response.json()
    opportunities = data["data"]["allOpportunity"]["data"]

    os.makedirs("data", exist_ok=True)
    with open("data/opportunities.json", "w", encoding="utf-8") as f:
        json.dump(opportunities, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved {len(opportunities)} opportunities.")
