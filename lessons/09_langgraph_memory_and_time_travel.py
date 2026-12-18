"""
LESSON 09 - Persistence: memory across turns, and time travel
=============================================================
Give `compile()` a CHECKPOINTER and LangGraph saves a snapshot of the state after every step.
Snapshots are grouped by `thread_id`. That one feature gives you:

   * conversation memory     (same thread_id -> state carried over between .invoke calls)
   * crash recovery / resume
   * human-in-the-loop       (lesson 10)
   * time travel             (inspect any past snapshot, edit it, replay from there)

InMemorySaver lives in RAM (great for learning). In production swap in SqliteSaver /
PostgresSaver - the graph code doesn't change.

Run:   python lessons/09_langgraph_memory_and_time_travel.py
"""
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from lab import banner, get_chat_model, show

# A fake "LLM" whose reply depends on the history it receives, so memory is visible offline.
def smart_reply(messages):
    humans = [m.content for m in messages if m.type == "human"]
    last = humans[-1].lower()
    if "my name is" in last:
        return f"Nice to meet you, {humans[-1].split('is')[-1].strip(' .!')}!"
    if "my name" in last:
        names = [h.split("is")[-1].strip(" .!") for h in humans if "my name is" in h.lower()]
        return f"Your name is {names[-1]}." if names else "I don't know your name yet."
    return "Okay."

model = get_chat_model(script=[smart_reply])

def chatbot(state: MessagesState) -> dict:
    return {"messages": [model.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")

# ---------------------------------------------------------------------------------------
banner("1. Without a checkpointer: no memory")
# ---------------------------------------------------------------------------------------
amnesiac = builder.compile()
amnesiac.invoke({"messages": [HumanMessage("Hi, my name is Ada.")]})
r = amnesiac.invoke({"messages": [HumanMessage("What is my name?")]})
show("amnesiac says", r["messages"][-1].content)

# ---------------------------------------------------------------------------------------
banner("2. With a checkpointer + thread_id: memory")
# ---------------------------------------------------------------------------------------
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)
alice = {"configurable": {"thread_id": "alice"}}     # <- the conversation's identity
bob = {"configurable": {"thread_id": "bob"}}

graph.invoke({"messages": [HumanMessage("Hi, my name is Ada.")]}, alice)
r = graph.invoke({"messages": [HumanMessage("What is my name?")]}, alice)     # only the NEW message is sent
show("alice thread", r["messages"][-1].content)
r = graph.invoke({"messages": [HumanMessage("What is my name?")]}, bob)       # different thread, empty history
show("bob thread (isolated)", r["messages"][-1].content)

# ---------------------------------------------------------------------------------------
banner("3. Inspect state: get_state")
# ---------------------------------------------------------------------------------------
snap = graph.get_state(alice)
show("messages in alice's thread", [(m.type, m.content) for m in snap.values["messages"]])
show("next nodes to run (empty = finished)", snap.next)
show("checkpoint id", snap.config["configurable"]["checkpoint_id"])

# ---------------------------------------------------------------------------------------
banner("4. Time travel: list every checkpoint, newest first")
# ---------------------------------------------------------------------------------------
history = list(graph.get_state_history(alice))
for s in history:
    print(f"   step={s.metadata['step']:>2}  next={s.next!s:<14} msgs={len(s.values.get('messages', []))}  id=...{s.config['configurable']['checkpoint_id'][-6:]}")

# ---------------------------------------------------------------------------------------
banner("5. Fork the past: rewind to just before the 2nd question and ask something else")
# ---------------------------------------------------------------------------------------
# Find the checkpoint where only the first exchange (2 messages) existed.
past = next(s for s in history if len(s.values.get("messages", [])) == 2 and not s.next)
show("rewinding to", [(m.type, m.content) for m in past.values["messages"]])
# Invoking with a *past* config + new input creates a NEW branch; the original is untouched.
branch = graph.invoke({"messages": [HumanMessage("Say anything.")]}, past.config)
show("forked branch last msg", branch["messages"][-1].content)
show("original thread untouched by the fork (still 4 msgs)", len(graph.get_state(alice).values["messages"]))

# ---------------------------------------------------------------------------------------
banner("6. update_state: edit state by hand (as if a node had written it)")
# ---------------------------------------------------------------------------------------
graph.update_state(alice, {"messages": [AIMessage("(note injected by a human operator)")]})
show("last message now", graph.get_state(alice).values["messages"][-1].content)
