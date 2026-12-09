"""The HTTP API for the member chat.

    uvicorn app.server:app --port 8000

POST /api/chat with {"member_id": "M-1001", "message": "..."}. Add
"include_trace": true to also get which agents ran, the variation each was
served, and what each was handed. The end-to-end evals use the trace; the app
leaves it off.
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from launchdarkly_ai_server import init_client, shutdown
from pydantic import BaseModel

from .chat import chat
from .members import get_member

load_dotenv()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_client({"sdkKey": os.environ["LD_SDK_KEY"]})
    try:
        yield
    finally:
        await shutdown()


app = FastAPI(title="ToggleHealth member chat", lifespan=lifespan)


class ChatRequest(BaseModel):
    member_id: str
    message: str
    include_trace: bool = False


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat")
async def api_chat(request: ChatRequest) -> dict:
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message is empty")
    try:
        member = get_member(request.member_id)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err.args[0])) from None
    return await chat(request.message, member, include_trace=request.include_trace)
