"""
LESSON 02 - Runnables: the one interface behind everything
==========================================================
`prompt | model | parser` worked because each piece is a `Runnable`. You can make your own
Runnables out of plain Python functions and combine them in four ways:

    sequence  a | b                      run in order
    parallel  RunnableParallel({...})    run several on the same input, collect a dict
    passthru  RunnablePassthrough        forward the input unchanged (often with .assign)
    branch    RunnableBranch / a function that *returns* a Runnable

Run:   python lessons/02_lcel_runnables.py
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (RunnableBranch, RunnableLambda, RunnableParallel,
                                      RunnablePassthrough)

from lab import banner, get_chat_model, show, trace_config

# ---------------------------------------------------------------------------------------
banner("1. RunnableLambda: any function becomes a chain step")
# ---------------------------------------------------------------------------------------
def shout(text: str) -> str:
    return text.upper() + "!"

# Note: a bare function inside a `|` chain is auto-wrapped, but wrapping explicitly
# gives it a name that shows up in traces.
shout_step = RunnableLambda(shout).with_config(run_name="shout")
pipeline = RunnableLambda(lambda s: s.strip()) | shout_step
show("pipeline.invoke('  hello ')", pipeline.invoke("  hello "))

# ---------------------------------------------------------------------------------------
banner("2. RunnableParallel: fan-out on the same input, get a dict back")
# ---------------------------------------------------------------------------------------
parallel = RunnableParallel(
    length=RunnableLambda(len),
    words=RunnableLambda(lambda s: s.split()),
    upper=RunnableLambda(str.upper),
)
show("parallel.invoke", parallel.invoke("lang graph rocks"))
# A plain dict inside a chain is shorthand for RunnableParallel:
show("dict shorthand", ({"n": len, "s": str.upper} | RunnableLambda(lambda d: f"{d['s']} has {d['n']} chars")).invoke("abc"))

# ---------------------------------------------------------------------------------------
banner("3. RunnablePassthrough.assign: keep the input AND add computed fields")
# ---------------------------------------------------------------------------------------
# Extremely common in RAG: keep `question`, add `context`.
enrich = RunnablePassthrough.assign(
    context=lambda d: f"[docs about {d['question']}]",
    n_chars=lambda d: len(d["question"]),
)
show("enrich.invoke", enrich.invoke({"question": "langgraph"}))

# ---------------------------------------------------------------------------------------
banner("4. Routing: send input down different paths")
# ---------------------------------------------------------------------------------------
math_chain = RunnableLambda(lambda d: f"math path -> {eval(d['q'], {'__builtins__': {}})}")  # toy only!
chat_chain = RunnableLambda(lambda d: f"chat path -> you said: {d['q']}")

router = RunnableBranch(
    (lambda d: any(c in d["q"] for c in "+-*/"), math_chain),   # (condition, runnable) pairs
    chat_chain,                                                  # default
)
show("router('2+3*4')", router.invoke({"q": "2+3*4"}))
show("router('hi there')", router.invoke({"q": "hi there"}))
# (In LangGraph you'll do this with conditional edges - lesson 06 - which is more powerful.)

# ---------------------------------------------------------------------------------------
banner("5. A realistic mini-chain, with the tracer on")
# ---------------------------------------------------------------------------------------
model = get_chat_model(script=["LangGraph models agents as state machines over a graph."])
prompt = ChatPromptTemplate.from_template("Context: {context}\nQuestion: {question}\nAnswer briefly.")
rag_like = (
    RunnablePassthrough.assign(context=RunnableLambda(lambda d: "LangGraph = stateful graphs for agents"))
    | prompt | model | StrOutputParser()
)
show("answer", rag_like.invoke({"question": "What is LangGraph?"}, config=trace_config()))

# ---------------------------------------------------------------------------------------
banner("6. Visualise a chain")
# ---------------------------------------------------------------------------------------
# Every Runnable can describe its own graph. (LangGraph graphs can do this too - lesson 11.)
rag_like.get_graph().print_ascii()

# ---------------------------------------------------------------------------------------
banner("7. Reliability helpers: fallbacks and retries are just methods")
# ---------------------------------------------------------------------------------------
calls = {"n": 0}
def flaky(x):
    calls["n"] += 1
    if calls["n"] < 3:
        raise RuntimeError(f"transient failure #{calls['n']}")
    return f"ok after {calls['n']} tries"

show("with_retry", RunnableLambda(flaky).with_retry(stop_after_attempt=5, wait_exponential_jitter=False).invoke("x"))
always_bad = RunnableLambda(lambda x: 1 / 0)
show("with_fallbacks", always_bad.with_fallbacks([RunnableLambda(lambda x: "fallback value")]).invoke("x"))
