from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()


client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def is_spam(message):

    prompt = f"""
    Determine if this message is spam.
    Reply only SPAM or NOT_SPAM.

    Message:
    {message}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content.strip() == "SPAM"