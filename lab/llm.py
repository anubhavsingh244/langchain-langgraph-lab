"""
Model factory for the lab.

WHY THIS EXISTS
---------------
Most tutorials need an API key. This lab doesn't: by default `get_chat_model()` returns a
`ScriptedChatModel`, a fake chat model that replies with lines YOU scripted. That means:
  * every lesson runs offline, free, and *deterministically*
  * you can see exactly what flows through the framework without LLM randomness
  * you can still swap in a real model (set ANTHROPIC_API_KEY or OPENAI_API_KEY in .env)

A chat model in LangChain is just a `Runnable` that maps  list[BaseMessage] -> AIMessage.
Reading `ScriptedChatModel` below is itself a mini-lesson in how to implement one.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Iterator, Sequence, Union

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

load_dotenv()

# A script entry is: a string, a ready-made AIMessage (e.g. with tool_calls),
# or a function(messages) -> str | AIMessage so replies can depend on the input.
ScriptItem = Union[str, AIMessage, Callable[[list[BaseMessage]], Union[str, AIMessage]]]


class ScriptedChatModel(BaseChatModel):
    """A fake chat model that returns pre-written replies, one per call, in order."""

    script: list[Any]          # the replies (see ScriptItem)
    cursor: int = 0            # which reply comes next; wraps around at the end
    calls: list[list[BaseMessage]] = []  # every prompt it received -> great for asserting/debugging

    @property
    def _llm_type(self) -> str:  # shown in traces
        return "scripted-fake"

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        item = self.script[self.cursor % len(self.script)]
        self.cursor += 1
        self.calls.append(list(messages))
        if callable(item):
            item = item(messages)
        return item if isinstance(item, AIMessage) else AIMessage(content=item)

    # --- the one method every chat model MUST implement -----------------------------
    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    # --- optional: lets `.stream()` yield word-by-word like a real model -------------
    def _stream(self, messages: list[BaseMessage], stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any
                ) -> Iterator[ChatGenerationChunk]:
        msg = self._next(messages)
        if msg.tool_calls:  # tool calls can't be split into words; emit whole
            yield ChatGenerationChunk(message=AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls))
            return
        words = str(msg.content).split(" ")
        for i, w in enumerate(words):
            token = w + (" " if i < len(words) - 1 else "")
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk

    # --- tool calling: a real model needs to be told about tools. Ours ignores the
    # schemas (the script already contains the tool calls), but must accept the call
    # so that `model.bind_tools(...)` works in agent code.
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        return self


def tool_call_msg(name: str, args: dict, call_id: str = "call_1", text: str = "") -> AIMessage:
    """Build an AIMessage that asks to run a tool. This is what real models emit."""
    return AIMessage(content=text, tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def using_real_model() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))


def get_chat_model(script: list[ScriptItem] | None = None, **kwargs: Any) -> BaseChatModel:
    """Return a real chat model if an API key is configured, else a scripted fake.

    `script` is only used by the fake. Lessons pass the replies they expect so the
    walkthrough makes sense offline; with a real model the replies will differ.
    """
    if os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic  # pip install -e '.[anthropic]'
        return ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), **kwargs)
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI  # pip install -e '.[openai]'
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), **kwargs)
    return ScriptedChatModel(script=script or ["(scripted reply)"], calls=[])
