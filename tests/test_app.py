"""API tests for the Playground (offline demo model). Run: pytest -q tests/test_app.py"""
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.server import app

client = TestClient(app)

def chat(thread, **body):
    r = client.post("/api/chat", json={"thread_id": thread, **body})
    assert r.status_code == 200
    return [json.loads(l) for l in r.text.splitlines() if l.strip()]

@pytest.fixture
def thread():
    return "t-" + uuid.uuid4().hex[:6]

def test_calculator_runs_through_tools_node(thread):
    ev = chat(thread, message="what is 12 * (3 + 4)?")
    nodes = [e["node"] for e in ev if e["type"] == "node"]
    assert nodes == ["agent", "tools", "agent"]
    final = [e for e in ev if e["type"] == "node"][-1]["messages"][-1]["content"]
    assert "84" in final
    assert ev[-1]["type"] == "done" and ev[-1]["next"] == []

def test_memory_across_turns(thread):
    chat(thread, message="my name is Ada")
    ev = chat(thread, message="what is my name?")
    assert "Ada" in ev[0]["messages"][0]["content"]

def test_email_pauses_then_approves(thread):
    ev = chat(thread, message="email bob@example.com saying lunch at 1?")
    assert ev[-2]["type"] == "interrupt" and ev[-2]["payload"]["calls"][0]["name"] == "send_email"
    assert ev[-1]["next"] == ["approve"]
    ev = chat(thread, resume="yes")
    assert [e["node"] for e in ev if e["type"] == "node"][-2:] == ["tools", "agent"]
    assert "Done" in ev[-2]["messages"][-1]["content"]

def test_email_denied_sends_nothing(thread):
    chat(thread, message="email bob@example.com saying hi")
    ev = chat(thread, resume="no")
    msgs = client.get("/api/state", params={"thread_id": thread}).json()["messages"]
    assert not any(m["role"] == "tool" and "email sent" in m["content"] for m in msgs)
    assert "did not send" in ev[-2]["messages"][-1]["content"]

def test_threads_are_isolated(thread):
    chat(thread, message="my name is Ada")
    other = chat("t-" + uuid.uuid4().hex[:6], message="what is my name?")
    assert "don't know" in other[0]["messages"][0]["content"]

def test_graph_and_index():
    assert "agent" in client.get("/api/graph").json()["ascii"]
    assert "LangGraph Playground" in client.get("/").text
