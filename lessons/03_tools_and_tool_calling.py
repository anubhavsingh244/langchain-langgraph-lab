"""
LESSON 03 - Tools and tool calling
==================================
A "tool" is a Python function + a name + a description + an argument schema.
The model never runs tools. It *asks* for them: its AIMessage carries `tool_calls`, and YOUR
code (or LangGraph's ToolNode) runs the function and replies with a ToolMessage.

    Human -> AI(tool_calls=[add(2,3)]) -> Tool(result=5) -> AI("The answer is 5")

This lesson does that loop by hand, so lesson 08 (agents) will feel obvious.
Run:   python lessons/03_tools_and_tool_calling.py
"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from lab import banner, get_chat_model, pause, show
from lab.llm import tool_call_msg

# ---------------------------------------------------------------------------------------
banner("1. Define tools with @tool  (docstring + type hints = the schema the LLM sees)")
# ---------------------------------------------------------------------------------------
@tool
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""      # <- this docstring is sent to the model!
    return a + b

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return {"paris": "18C and cloudy", "tokyo": "26C and sunny"}.get(city.lower(), "unknown city")

tools = [add, get_weather]
show("name", add.name)
show("description", add.description)
show("args schema (JSON Schema the LLM receives)", add.args)
show("call a tool directly", add.invoke({"a": 2, "b": 3}))

# ---------------------------------------------------------------------------------------
banner("2. The model asks for a tool call")
# ---------------------------------------------------------------------------------------
# `bind_tools` attaches the schemas to every request. (Our fake just replays the script.)
model = get_chat_model(script=[
    tool_call_msg("add", {"a": 2, "b": 3}, call_id="call_abc"),        # turn 1: request a tool
    "2 + 3 equals 5.",                                                   # turn 2: final answer
]).bind_tools(tools)

history = [HumanMessage("What is 2 + 3? Use the tool.")]
ai = model.invoke(history)
show("ai.tool_calls", ai.tool_calls)
assert ai.tool_calls, "the model should have asked for a tool"
pause("The model has NOT run anything. Look at ai.tool_calls[0] - name, args, id.")

# ---------------------------------------------------------------------------------------
banner("3. We run the tool and report back with a ToolMessage")
# ---------------------------------------------------------------------------------------
tool_by_name = {t.name: t for t in tools}
history.append(ai)                                       # keep the AI's request in the history
for call in ai.tool_calls:
    result = tool_by_name[call["name"]].invoke(call["args"])
    # tool_call_id MUST match the call's id, so the model can pair request and result.
    history.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"]))

show("history so far", [(m.type, m.content or m.tool_calls) for m in history])

# ---------------------------------------------------------------------------------------
banner("4. Model sees the result and answers")
# ---------------------------------------------------------------------------------------
final = model.invoke(history)
show("final answer", final.content)

# ---------------------------------------------------------------------------------------
banner("5. Errors in tools: let the model see them")
# ---------------------------------------------------------------------------------------
@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return a / b

try:
    divide.invoke({"a": 1, "b": 0})
except ZeroDivisionError as e:
    # In an agent you'd return this text as the ToolMessage so the model can self-correct.
    show("tool raised", repr(e))

try:
    add.invoke({"a": "not-a-number", "b": 1})            # schema validation happens before your code
except Exception as e:
    show("bad args are rejected by pydantic validation", type(e).__name__)

print("\nTakeaway: loop { model -> tool_calls? -> run tools -> ToolMessages -> model } until no tool_calls.")
print("That loop is exactly what LangGraph's ReAct agent automates (lesson 08).")
