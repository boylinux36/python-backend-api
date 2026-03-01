from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from memory_engine import MemoryEngine
from spam_service import is_spam
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

memory = MemoryEngine()

class MessageRequest(BaseModel):
    message: str


@app.get("/")
def status():
    return {
        "status": "Ok"
    }


@app.post("/process-message")
async def process_message(request: MessageRequest):

    if is_spam(request.message):
        return {"status": "spam_detected"}

    context = memory.retrieve(request.message)

    prompt = f"""
    Context:
    {context}

    User message:
    {request.message}

    Generate a helpful reply.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        
        messages=[{"role": "user", "content": prompt}]
    )

    reply = response.choices[0].message.content

    memory.store(request.message)
    memory.store(reply)

    return {
        "status": "ok",
        "reply": reply
    }


