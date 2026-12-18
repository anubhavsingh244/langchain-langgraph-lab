"""
LESSON 06 - Conditional edges and loops
=======================================
A *conditional edge* calls a router function that looks at the state and returns the NAME of
the next node. Route back to an earlier node and you have a loop - the thing plain chains
cannot do, and the reason agents are built on LangGraph.

Example: a "write -> critique -> revise" loop that stops when the critic is happy
(or after a max number of rounds, ALWAYS add a guard against infinite loops).

Run:   python lessons/06_langgraph_routing_and_loops.py
"""
from typing import Literal, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from lab import banner, get_chat_model, show

MAX_ROUNDS = 3

class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    rounds: int

# Scripted replies: writer drafts, critic complains, writer revises, critic approves.
writer_llm = get_chat_model(script=["Draft v1: LangGraph is a library.",
                                    "Draft v2: LangGraph is a library for building stateful agent graphs."])
critic_llm = get_chat_model(script=["Too vague. Mention state and agents.", "APPROVED"])

writer = ChatPromptTemplate.from_template(
    "Write one sentence about {topic}. Previous draft: {draft}. Feedback: {feedback}"
) | writer_llm | StrOutputParser()
critic = ChatPromptTemplate.from_template("Critique this sentence, or say APPROVED: {draft}") | critic_llm | StrOutputParser()

def write(state: State) -> dict:
    draft = writer.invoke(state)
    print(f"   [write  round {state['rounds'] + 1}] {draft}")
    return {"draft": draft, "rounds": state["rounds"] + 1}

def critique(state: State) -> dict:
    fb = critic.invoke(state)
    print(f"   [critic] {fb}")
    return {"feedback": fb}

# The router: returns a node name (or END). Literal[...] is optional but documents the options
# AND lets LangGraph draw the possible edges in the diagram.
def route_after_critique(state: State) -> Literal["write", "__end__"]:
    if "APPROVED" in state["feedback"]:
        print("   [router] approved -> END")
        return END
    if state["rounds"] >= MAX_ROUNDS:
        print("   [router] max rounds hit -> END")
        return END
    print("   [router] needs work -> back to write")
    return "write"

builder = StateGraph(State)
builder.add_node("write", write)
builder.add_node("critique", critique)
builder.add_edge(START, "write")
builder.add_edge("write", "critique")
builder.add_conditional_edges("critique", route_after_critique)   # <- the decision point
graph = builder.compile()

banner("Graph shape (dotted line = conditional edge)")
print(graph.get_graph().draw_ascii())

banner("Run the loop")
final = graph.invoke({"topic": "LangGraph", "draft": "", "feedback": "", "rounds": 0})
show("final state", final)

banner("Safety net: recursion_limit")
# LangGraph stops runaway loops by itself after `recursion_limit` steps (default 25) and raises
# GraphRecursionError. You can lower it per call to fail fast while developing.
from langgraph.errors import GraphRecursionError

def endless(state: State) -> dict:
    return {"rounds": state["rounds"] + 1}

loop = StateGraph(State)
loop.add_node("spin", endless)
loop.add_edge(START, "spin")
loop.add_edge("spin", "spin")            # unconditional self loop = bug!
try:
    loop.compile().invoke({"topic": "", "draft": "", "feedback": "", "rounds": 0}, config={"recursion_limit": 5})
except GraphRecursionError as e:
    show("caught GraphRecursionError", str(e).splitlines()[0])
