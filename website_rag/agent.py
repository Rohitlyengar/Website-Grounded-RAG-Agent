from __future__ import annotations

from typing import Any, TypedDict

from langchain_chroma import Chroma
from langchain_community.callbacks.manager import get_openai_callback
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .config import Settings
from .usage import UsageRecord, cost_for, estimate_tokens


class GroundedAnswer(BaseModel):
    answer: str = Field(description="A concise answer using only the supplied website context.")
    enough_information: bool = Field(description="True only when the website context supports the answer.")
    source_ids: list[str] = Field(default_factory=list, description="IDs of context passages that support the answer.")
    source_urls: list[str] = Field(default_factory=list, description="URLs corresponding to the supporting source IDs.")


class AgentState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: GroundedAnswer
    usage: UsageRecord


SYSTEM_PROMPT = """You are a website-grounded question-answering agent.
Answer ONLY from the WEBSITE CONTEXT below. Do not use general knowledge, prior training, or guesses.
If the context does not contain enough information, set enough_information to false and answer exactly:
"I don't have enough information in the crawled website to answer that."
Every factual answer must cite one or more supplied source IDs. Never invent a source ID.
Prefer a short, direct answer. The source URLs will be attached by the application.

WEBSITE CONTEXT:
{context}
"""
ABSTENTION = "I don't have enough information in the crawled website to answer that."


def _context(documents: list[Document]) -> tuple[str, dict[str, str]]:
    source_map: dict[str, str] = {}
    blocks: list[str] = []
    for index, document in enumerate(documents):
        source_id = f"S{index + 1}"
        source_map[source_id] = str(document.metadata.get("source", ""))
        blocks.append(
            f"[{source_id}] URL: {source_map[source_id]}\n"
            f"Title: {document.metadata.get('title', '')}\n"
            f"Content:\n{document.page_content}"
        )
    return "\n\n---\n\n".join(blocks), source_map


def _ground_answer(answer: GroundedAnswer, source_map: dict[str, str]) -> GroundedAnswer:
    valid_ids = [source_id for source_id in answer.source_ids if source_id in source_map]
    unsupported = "not enough information" in answer.answer.lower()
    if not answer.enough_information or not valid_ids or unsupported:
        return GroundedAnswer(answer=ABSTENTION, enough_information=False)
    return GroundedAnswer(
        answer=answer.answer,
        enough_information=True,
        source_ids=valid_ids,
        source_urls=[source_map[source_id] for source_id in valid_ids],
    )


def make_agent(settings: Settings) -> Any:
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    vector_store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.persist_dir),
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": settings.retrieval_k})
    llm = ChatOpenAI(model=settings.chat_model, temperature=0)
    structured_llm = llm.with_structured_output(GroundedAnswer)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Question: {question}"),
    ])

    def retrieve(state: AgentState) -> dict[str, object]:
        return {"documents": retriever.invoke(state["question"])}

    def generate(state: AgentState) -> dict[str, object]:
        context, source_map = _context(state.get("documents", []))
        chain = prompt | structured_llm
        with get_openai_callback() as callback:
            model_answer = chain.invoke({"question": state["question"], "context": context})
        answer = _ground_answer(model_answer, source_map)
        query_embedding_tokens = estimate_tokens(state["question"], settings.embedding_model)
        input_tokens = int(getattr(callback, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(callback, "completion_tokens", 0) or 0)
        if not input_tokens:
            input_tokens = estimate_tokens(context + state["question"], settings.chat_model)
        if not output_tokens:
            output_tokens = estimate_tokens(answer.answer, settings.chat_model)
        usage = UsageRecord(
            operation="query",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            embedding_tokens=query_embedding_tokens,
            estimated_cost_usd=cost_for(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                embedding_tokens=query_embedding_tokens,
                input_rate=settings.chat_input_usd_per_1m,
                output_rate=settings.chat_output_usd_per_1m,
                embedding_rate=settings.embedding_usd_per_1m,
            ),
            notes=f"Retrieved {len(state.get('documents', []))} chunks; query embedding tokens are estimated from the question.",
        )
        return {"answer": answer, "usage": usage}

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


def ask(settings: Settings, question: str) -> tuple[GroundedAnswer, UsageRecord]:
    result = make_agent(settings).invoke({"question": question})
    answer: GroundedAnswer = result["answer"]
    usage: UsageRecord = result["usage"]
    return answer, usage
