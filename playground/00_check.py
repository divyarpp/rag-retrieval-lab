from dotenv import load_dotenv
from google import genai

load_dotenv()              # reads .env into environment variables
client = genai.Client()    # automatically uses GEMINI_API_KEY
r = client.models.generate_content(model="gemini-3.5-flash-lite", contents="Say hi in 5 words")
print(r.text)