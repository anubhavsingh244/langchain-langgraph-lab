"""
The agent graph behind the Playground app. Read this file top to bottom: it is lessons 08-10
combined into something you can chat with.

        START -> agent --(no tool calls)--------------------------> END
                   |  \
                   |   +--(sensitive tool, e.g. send_email)--> approve --yes--> tools --+
                   |                                              |                      |
                   +--(safe tools)--------------------------------+--> tools ----------+--> agent
                                                                  no -> agent (tool "denied")
"""
from __future__ import annotations

import ast
import operator
import re
import uuid
from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from lab import get_chat_model

# ----------------------------------------------------------------------------- tools
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}

def _safe_eval(node):
    """Evaluate arithmetic only (never use eval() on user text)."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")

@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '12 * (3 + 4)'."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval")))
    except Exception as e:  # returned to the model so it can correct itself
        return f"error: {e}"

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    data = {"paris": "18C and cloudy", "tokyo": "26C and sunny", "london": "12C and rainy",
            "delhi": "31C and hazy", "new york": "9C and windy"}
    return data.get(city.lower().strip(), f"no data for {city}")

@tool
def send_email(to: str, body: str) -> str:
    """Send an email. (Simulated: nothing is really sent.) Requires human approval."""
    return f"email sent to {to}: {body!r}"

TOOLS = [calculator, get_weather, send_email]
SENSITIVE = {"send_email"}     # tools that need a human's OK before running

# ------------------------------------------------------------- the offline "demo brain"
def _tc(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}])

HELP = ("I'm the offline demo model (rule-based, so you can see the graph without an API key). Try:\n"
        "• what is 12 * (3 + 4)?\n• weather in Tokyo\n• email bob@example.com saying lunch at 1?\n"
        "• my name is Ada, then later: what is my name?")

def demo_brain(messages):
    """Stands in for an LLM: decides on tool calls from the latest message, and writes a final
    answer once tool results are in. Real models do this with learned judgement; the *graph*
    around it is identical."""
    last = messages[-1]
    if isinstance(last, ToolMessage):                       # tool results are in -> answer
        results = []
        for m in reversed(messages):
            if not isinstance(m, ToolMessage):
                break
            results.append(m)
        out = []
        for m in reversed(results):
            if "denied" in str(m.content):
                out.append("Okay, I did not send it.")
            elif m.name == "calculator":
                out.append(f"The result is {m.content}.")
            elif m.name == "get_weather":
                out.append(f"The weather is {m.content}.")
            else:
                out.append(f"Done: {m.content}")
        return " ".join(out)
    text = str(last.content)
    low = text.lower()
    if "email" in low:
        to = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
        body = re.split(r"\bsaying\b|\bthat\b", text, maxsplit=1)
        return _tc("send_email", {"to": to.group(0) if to else "unknown@example.com",
                                  "body": body[1].strip(" ?.") if len(body) > 1 else "Hello!"})
    if "weather" in low:
        m = re.search(r"weather (?:in|for|at) ([A-Za-z ]+)", text, re.I)
        return _tc("get_weather", {"city": (m.group(1) if m else "Paris").strip(" ?.")})
    expr = re.findall(r"[\d.]+(?:\s*[-+*/%^()]\s*[\d.()]+)+|\(\s*[\d.]+[^a-z]*\)", text)
    if expr:
        return _tc("calculator", {"expression": max(expr, key=len).replace("^", "**").strip(" ?.")})
    name = re.search(r"my name is ([A-Za-z]+)", text, re.I)
    if name:
        return f"Nice to meet you, {name.group(1)}!"
    if "my name" in low:
        names = [re.search(r"my name is ([A-Za-z]+)", str(m.content), re.I)
                 for m in messages if m.type == "human"]
        names = [n.group(1) for n in names if n]
        return f"Your name is {names[-1]}." if names else "I don't know your name yet."
    return HELP

# ------------------------------------------------------------------------------ graph
SYSTEM = SystemMessage("You are a helpful assistant. Use tools when useful. Be concise.")
model = get_chat_model(script=[demo_brain]).bind_tools(TOOLS)

def agent(state: MessagesState) -> dict:
    """Call the model with the whole history (plus the system prompt, which isn't stored)."""
    return {"messages": [model.invoke([SYSTEM, *state["messages"]])]}

def route_after_agent(state: MessagesState) -> Literal["approve", "tools", "__end__"]:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", [])
    if not calls:
        return END
    return "approve" if any(c["name"] in SENSITIVE for c in calls) else "tools"

def approve(state: MessagesState) -> Command[Literal["tools", "agent"]]:
    """Pause for a human. On resume, `interrupt()` returns whatever the UI sent back."""
    calls = [c for c in state["messages"][-1].tool_calls if c["name"] in SENSITIVE]
    decision = interrupt({"type": "approval", "calls": [{"name": c["name"], "args": c["args"]} for c in calls]})
    if decision == "yes":
        return Command(goto="tools")
    # Denied: every tool call still needs a ToolMessage answer, or the model's history is invalid.
    denials = [ToolMessage(content="denied by user", tool_call_id=c["id"], name=c["name"])
               for c in state["messages"][-1].tool_calls]
    return Command(goto="agent", update={"messages": denials})

def build_graph(checkpointer=None):
    b = StateGraph(MessagesState)
    b.add_node("agent", agent)
    b.add_node("approve", approve)
    b.add_node("tools", ToolNode(TOOLS))
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", route_after_agent)
    b.add_edge("tools", "agent")
    return b.compile(checkpointer=checkpointer or InMemorySaver())
