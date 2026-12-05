import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(
    base_url=os.getenv("FREELLMAPI_BASE_URL", "http://127.0.0.1:31415/v1"),
    api_key=os.environ["FREELLMAPI_KEY"],
)

def generate(system_prompt: str, user_prompt: str) -> str:
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "auto"),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    print(generate("You are a telecom assistant.", "What is GPON?"))