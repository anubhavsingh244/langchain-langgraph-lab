"""
LESSON 04 - Structured output and retrievers
============================================
Two more everyday LangChain ideas:

  A. Getting typed data (not prose) out of a model     -> pydantic + parsers
  B. Fetching relevant documents for a question (RAG)  -> Retriever interface

Run:   python lessons/04_structured_output_and_retrievers.py
"""
import re
from typing import List

from langchain_core.documents import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from lab import banner, get_chat_model, show

# ---------------------------------------------------------------------------------------
banner("A1. Describe the shape you want with a pydantic model")
# ---------------------------------------------------------------------------------------
class Recipe(BaseModel):
    name: str = Field(description="name of the dish")
    minutes: int = Field(description="total cooking time in minutes")
    ingredients: List[str]

parser = PydanticOutputParser(pydantic_object=Recipe)
show("format instructions injected into the prompt", parser.get_format_instructions()[:200] + "...")

prompt = ChatPromptTemplate.from_template(
    "Give me a simple recipe using {food}.\n{format_instructions}"
).partial(format_instructions=parser.get_format_instructions())   # .partial pre-fills a variable

model = get_chat_model(script=['{"name": "Tomato pasta", "minutes": 20, "ingredients": ["pasta", "tomato", "salt"]}'])
recipe = (prompt | model | parser).invoke({"food": "tomato"})
show("typed result", recipe)
show("attribute access works", f"{recipe.name} takes {recipe.minutes} min")

# ---------------------------------------------------------------------------------------
banner("A2. When the model misbehaves: parse errors")
# ---------------------------------------------------------------------------------------
bad_model = get_chat_model(script=["Sure! Here is a recipe: pasta."])   # prose instead of JSON
try:
    (prompt | bad_model | parser).invoke({"food": "tomato"})
except Exception as e:
    show("OutputParserException", str(e)[:120])
# Real-world fix: with_structured_output(Recipe) on a real model uses native tool-calling,
# which is far more reliable than parsing text:   structured = real_model.with_structured_output(Recipe)

# ---------------------------------------------------------------------------------------
banner("B1. A Retriever is just: str -> list[Document]")
# ---------------------------------------------------------------------------------------
DOCS = [
    Document(page_content="LangGraph builds stateful agents as graphs of nodes and edges.", metadata={"src": "graph.md"}),
    Document(page_content="LCEL composes runnables using the pipe operator.", metadata={"src": "lcel.md"}),
    Document(page_content="Checkpointers save graph state so runs can resume.", metadata={"src": "persist.md"}),
    Document(page_content="Pasta needs salted boiling water.", metadata={"src": "cooking.md"}),
]

def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))

class KeywordRetriever(BaseRetriever):
    """Toy retriever: ranks docs by shared words. A real one would use embeddings + a vector store
    (e.g. InMemoryVectorStore(embedding).as_retriever()) but the *interface* is identical."""
    docs: List[Document]
    k: int = 2

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        q = words(query)
        scored = sorted(self.docs, key=lambda d: len(q & words(d.page_content)), reverse=True)
        return [d for d in scored[:self.k] if q & words(d.page_content)]

retriever = KeywordRetriever(docs=DOCS)
hits = retriever.invoke("how do graphs and agents work?")
show("retrieved", [(d.metadata["src"], d.page_content) for d in hits])

# ---------------------------------------------------------------------------------------
banner("B2. The classic RAG chain")
# ---------------------------------------------------------------------------------------
def format_docs(docs: List[Document]) -> str:
    return "\n".join(f"- {d.page_content}" for d in docs)

rag_prompt = ChatPromptTemplate.from_template("Use ONLY this context:\n{context}\n\nQuestion: {question}")
rag_model = get_chat_model(script=["LangGraph represents agents as graphs of nodes and edges."])

rag = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}   # fan-out: retrieve + keep question
    | rag_prompt | rag_model | StrOutputParser()
)
show("answer", rag.invoke("What is LangGraph and how do graphs work?"))
show("prompt the model actually saw", rag_model.calls[-1][0].content if hasattr(rag_model, "calls") else "(real model)")
