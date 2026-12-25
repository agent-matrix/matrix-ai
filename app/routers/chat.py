from __future__ import annotations

import json
import logging
from typing import Any, Iterator, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool, iterate_in_threadpool
from starlette.responses import StreamingResponse

from ..deps import get_settings
from ..core.config import Settings
from ..middleware import charge_model_call
from ..services.chat_service import get_chat_service

router = APIRouter()
logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 4000
UNAVAILABLE = "The assistant is temporarily unavailable. Please try again in a moment."


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: Optional[str] = None
    question: Optional[str] = None
    prompt: Optional[str] = None
    messages: Optional[List[ChatMessage]] = None
    style: Literal["short", "full"] = "short"  # full: Markdown, any length

    def as_text(self) -> str:
        text = self._question()
        if len(text) > MAX_QUESTION_CHARS:
            raise ValueError(f"The question is longer than {MAX_QUESTION_CHARS} characters")
        return text

    def _question(self) -> str:
        if self.query:
            return self.query
        if self.question:
            return self.question
        if self.prompt:
            return self.prompt
        if self.messages:
            for m in reversed(self.messages):
                if m.role.lower() == "user":
                    return m.content
            return self.messages[-1].content
        raise ValueError("Body must include 'query'/'question'/'prompt' or 'messages'")


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, settings: Settings = Depends(get_settings)):
    try:
        text = req.as_text()
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    charge_model_call()
    try:
        # the first call loads models, and every call blocks: use a thread
        svc = await run_in_threadpool(get_chat_service, settings)
        answer, sources = await run_in_threadpool(svc.full_answer if req.style == "full" else svc.answer_with_sources, text)
        return ChatResponse(answer=answer, sources=sources)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception:
        logger.exception("Chat failed")
        raise HTTPException(status_code=502, detail=UNAVAILABLE)


@router.get("/chat", response_model=ChatResponse)
async def chat_get(query: str = Query(..., max_length=MAX_QUESTION_CHARS), settings: Settings = Depends(get_settings)):
    charge_model_call()
    try:
        svc = await run_in_threadpool(get_chat_service, settings)
        answer, sources = await run_in_threadpool(svc.answer_with_sources, query)
        return ChatResponse(answer=answer, sources=sources)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception:
        logger.exception("Chat failed")
        raise HTTPException(status_code=502, detail=UNAVAILABLE)


def _sse_line(obj: Any) -> str:
    payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return f"data: {payload}\n\n"


@router.get("/chat/stream")
async def chat_stream(query: str = Query(..., max_length=MAX_QUESTION_CHARS), settings: Settings = Depends(get_settings)):
    """
    SSE of token deltas. We iterate the sync streaming client in a threadpool
    so the event loop stays free.
    """
    charge_model_call()

    def sync_stream() -> Iterator[str]:
        # send anti-buffer padding + ping immediately, as comments: clients
        # read every data line as part of the answer
        yield ":" + (" " * 2048) + "\n\n"
        yield "retry: 1500\n\n"
        yield ": ping\n\n"

        any_tokens = False
        try:
            for token in get_chat_service(settings).stream_answer(query):
                if token:
                    any_tokens = True
                    yield _sse_line({"delta": token})
            if not any_tokens:
                yield _sse_line({"delta": ""})
            yield _sse_line("[DONE]")
        except GeneratorExit:
            return
        except Exception:
            logger.exception("Chat stream failed")
            yield _sse_line({"error": UNAVAILABLE})

    headers = {
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
        "Content-Encoding": "identity",
    }
    # iterate the sync generator in a threadpool (non-blocking for the loop)
    return StreamingResponse(
        iterate_in_threadpool(sync_stream()),
        media_type="text/event-stream; charset=utf-8",
        headers=headers,
    )


@router.post("/chat/stream")
async def chat_stream_post(req: ChatRequest, settings: Settings = Depends(get_settings)):
    try:
        q = req.as_text()
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return await chat_stream(query=q, settings=settings)
