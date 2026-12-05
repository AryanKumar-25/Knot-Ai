import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)  # .env wins over stale Windows environment variables
key = os.getenv("GOOGLE_API_KEY")
print("key loaded:", bool(key), "| length:", len(key) if key else 0)

c = OpenAI(api_key=key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

try:
    print("models:", [m.id for m in c.models.list()])
except Exception as e:
    print("LIST ERROR:", e)

for m in ["gemini-3.5-flash", "gemini-2.5-flash"]:
    try:
        r = c.chat.completions.create(model=m, messages=[{"role": "user", "content": "hi"}])
        print(m, "OK:", r.choices[0].message.content)
    except Exception as e:
        print(m, "ERROR:", getattr(e, "body", e))
