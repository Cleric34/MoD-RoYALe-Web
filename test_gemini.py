import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

response = client.interactions.create(
    model=os.environ["GEMINI_MODEL"],
    input="""
A Clash Royale bot has 8 elixir.
The opponent deploys a group of troops.
The bot deploys Mega Knight and eliminates them.
Explain this tactical decision in two simple sentences.
Do not invent information.
"""
)

print(response.output_text)
