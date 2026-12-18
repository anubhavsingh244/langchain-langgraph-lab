"""
FastAPI server for the Playground. Endpoints:

  POST /api/chat    {thread_id, message}  OR  {thread_id, resume: "yes"|"no"}
                    -> streams newline-delimited JSON events while the graph runs
  GET  /api/state   ?thread_id=...  -> current messages + which node is next
  GET  /api/graph   -> ASCII picture of the graph
  GET  /            -> the single-page UI

Run:  uvicorn app.server:app --reload      then open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel

from lab import using_real_model
from .agent import build_graph

app = FastAPI(title="LangGraph Playground")
graph = build_graph()          # one graph, one in-memory checkpointer: threads live as long as the server
STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    thread_id: str
    message: str | None = None   # a new user message...
    resume: str | None = None    # ...or the human's answer to a pending interrupt


def _msg(m) -> dict:
    return {"role": m.type, "content": m.content, "name": getattr(m, "name", None),
            "tool_calls": [{"name": c["name"], "args": c["args"]} for c in getattr(m, "tool_calls", [])]}


def _events(req: ChatRequest) -> Iterator[str]:
    cfg = {"configurable": {"thread_id": req.thread_id}}
    inp = Command(resume=req.resume) if req.resume is not None else {"messages": [HumanMessage(req.message or "")]}
    emit = lambda d: json.dumps(d) + "\n"
    try:
        # stream_mode="updates": one chunk per node, {node_name: its_update}
        for chunk in graph.stream(inp, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    yield emit({"type": "interrupt", "payload": update[0].value})
                else:
                    msgs = [_msg(m) for m in (update or {}).get("messages", [])]
                    yield emit({"type": "node", "node": node, "messages": msgs})
    except Exception as e:  # surface errors in the UI instead of a dead stream
        yield emit({"type": "error", "error": f"{type(e).__name__}: {e}"})
    snap = graph.get_state(cfg)
    yield emit({"type": "done", "next": list(snap.next), "n_messages": len(snap.values.get("messages", []))})


@app.post("/api/chat")
def chat(req: ChatRequest):
    return StreamingResponse(_events(req), media_type="application/x-ndjson")


@app.get("/api/state")
def state(thread_id: str):
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    return {"messages": [_msg(m) for m in snap.values.get("messages", [])], "next": list(snap.next)}


@app.get("/api/graph")
def graph_picture():
    return {"ascii": graph.get_graph().draw_ascii(), "real_model": using_real_model()}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
