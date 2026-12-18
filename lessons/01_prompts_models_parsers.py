"""
LESSON 01 - The three building blocks: Prompt -> Model -> Parser
================================================================
Almost every LangChain app is built from three kinds of parts:

    PromptTemplate   : turns your variables into messages        (dict -> PromptValue)
    ChatModel        : turns messages into an AI reply           (messages -> AIMessage)
    OutputParser     : turns the AI reply into something useful  (AIMessage -> str/dict/obj)

All three are *Runnables*: they share .invoke() / .stream() / .batch() / .ainvoke().
Run:   python lessons/01_prompts_models_parsers.py        (add TRACE=1 or PAUSE=1 to dig in)
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from lab import banner, get_chat_model, pause, show
from lab.debug import maybe_trace

# ---------------------------------------------------------------------------------------
banner("1. Messages are the currency of chat models")
# ---------------------------------------------------------------------------------------
# A conversation is a list of typed messages: System (rules), Human (user), AI (model),
# plus Tool messages (lesson 03).
messages = [
    SystemMessage("You are a pirate. Answer in one short sentence."),
    HumanMessage("What is LangChain?"),
]
model = get_chat_model(script=["Arr, it be a toolkit for wiring LLMs to yer own data and tools, matey!"])

reply = model.invoke(messages)          # .invoke = run once, return the final result
show("type of reply", type(reply).__name__)           # AIMessage
show("reply.content", reply.content)
show("reply.response_metadata", reply.response_metadata)  # token usage, stop reason (real models)
pause("Inspect `reply` - it is a plain pydantic object. Try `p reply.model_dump()`")

# ---------------------------------------------------------------------------------------
banner("2. Prompt templates: reusable, parameterised messages")
# ---------------------------------------------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {persona}. Answer in one short sentence."),
    ("human", "Explain {topic} to a beginner."),
])
show("input variables the prompt needs", prompt.input_variables)

prompt_value = prompt.invoke({"persona": "pirate", "topic": "LCEL"})
show("rendered messages", prompt_value.to_messages())

# ---------------------------------------------------------------------------------------
banner("3. Chaining with the | operator  (LCEL = LangChain Expression Language)")
# ---------------------------------------------------------------------------------------
# `a | b` builds a RunnableSequence: the output of `a` is fed to `b`.
chain = prompt | model | StrOutputParser()
show("chain type", type(chain).__name__)

answer = chain.invoke({"persona": "pirate", "topic": "LCEL"}, config=maybe_trace())
show("final answer (a plain str, thanks to StrOutputParser)", answer)

# ---------------------------------------------------------------------------------------
banner("4. Same chain, three calling styles")
# ---------------------------------------------------------------------------------------
streaming_model = get_chat_model(script=["Streaming means you get tokens as they are generated."])
stream_chain = prompt | streaming_model | StrOutputParser()

print("   .stream(): ", end="")
for token in stream_chain.stream({"persona": "teacher", "topic": "streaming"}):
    print(f"[{token}]", end="", flush=True)   # each [..] is one chunk
print()

batch_model = get_chat_model(script=["Answer A", "Answer B", "Answer C"])
batch_chain = prompt | batch_model | StrOutputParser()
outs = batch_chain.batch([{"persona": "p", "topic": t} for t in ("x", "y", "z")])
show(".batch() runs inputs in parallel threads, preserving order", outs)

# ---------------------------------------------------------------------------------------
banner("5. What did the model actually receive?  (debugging tip)")
# ---------------------------------------------------------------------------------------
# The fake model records every prompt, so you can verify your template rendered correctly.
# With a real model, use TRACE=1 (see lab/debug.py) or LangSmith for the same visibility.
if hasattr(model, "calls"):
    show("last prompt the model saw", [(m.type, m.content) for m in model.calls[-1]])

print("\nTakeaway: prompt | model | parser is the pattern. Next: composing more complex flows (02).")
