from __future__ import annotations

from pathlib import Path
import shutil

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from .config import Settings
from .crawler import load_pages
from .usage import UsageRecord, cost_for, estimate_tokens, save_usage


def build_documents(settings: Settings) -> list[Document]:
    pages = load_pages(settings.data_dir / "pages.jsonl")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    documents: list[Document] = []
    for page in pages:
        base = Document(
            page_content=page.text,
            metadata={"source": page.url, "title": page.title},
        )
        documents.extend(splitter.split_documents([base]))
    for index, document in enumerate(documents):
        document.metadata["chunk_id"] = index
    return documents


def ingest(settings: Settings, *, rebuild: bool = False) -> tuple[int, UsageRecord]:
    settings.ensure_directories()
    if rebuild and settings.persist_dir.exists():
        shutil.rmtree(settings.persist_dir)
    documents = build_documents(settings)
    if not documents:
        raise RuntimeError("No chunks found. Run crawl first and check data/pages.jsonl.")
    embeddings = OpenAIEmbeddings(model=settings.embedding_model)
    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=settings.collection_name,
        persist_directory=str(settings.persist_dir),
    )
    token_count = sum(estimate_tokens(document.page_content, settings.embedding_model) for document in documents)
    record = UsageRecord(
        operation="ingestion_embeddings",
        embedding_tokens=token_count,
        estimated_cost_usd=cost_for(
            embedding_tokens=token_count,
            input_rate=settings.chat_input_usd_per_1m,
            output_rate=settings.chat_output_usd_per_1m,
            embedding_rate=settings.embedding_usd_per_1m,
        ),
        notes=f"Estimated from {len(documents)} chunks; actual provider usage may differ slightly.",
    )
    save_usage(settings.data_dir / "usage.json", [record])
    return len(documents), record
