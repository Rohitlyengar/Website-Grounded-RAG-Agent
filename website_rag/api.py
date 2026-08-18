from __future__ import annotations

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .crawler import WebsiteCrawler, save_pages
from .usage import UsageRecord

app = FastAPI(
    title="Website-Grounded RAG Agent",
    description="Crawl a public website, build its vector index, and answer grounded questions.",
    version="0.1.0",
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, description="The natural-language question to answer.")


class UsageResponse(BaseModel):
    operation: str
    input_tokens: int
    output_tokens: int
    embedding_tokens: int
    estimated_cost_usd: float
    notes: str


class AskResponse(BaseModel):
    answer: str
    enough_information: bool
    source_ids: list[str]
    source_urls: list[str]
    usage: UsageResponse


def _settings(*, collection: str | None = None, retrieval_k: int | None = None) -> Settings:
    if retrieval_k is not None and not 1 <= retrieval_k <= 20:
        raise HTTPException(status_code=422, detail="X-Retrieval-K must be between 1 and 20.")
    return Settings.from_env(collection_name=collection, retrieval_k=retrieval_k)


def _usage_response(record: UsageRecord) -> UsageResponse:
    return UsageResponse(**record.to_dict())


@app.post("/crawl")
def crawl(
        x_seed_url: str | None = Header(default=None, alias="X-Seed-URL"),
        x_scope_prefix: str | None = Header(default=None, alias="X-Scope-Prefix"),
        x_max_pages: int | None = Header(default=None, alias="X-Max-Pages"),
) -> dict[str, object]:
    """Crawl bounded, same-host HTML content and save it for ingestion."""
    settings = _settings()
    seed_url = x_seed_url or settings.seed_url
    scope_prefix = x_scope_prefix or settings.scope_prefix
    max_pages = x_max_pages if x_max_pages is not None else settings.max_pages
    if max_pages < 1 or max_pages > 100:
        raise HTTPException(status_code=422, detail="X-Max-Pages must be between 1 and 100.")
    if not scope_prefix.startswith("/"):
        raise HTTPException(status_code=422, detail="X-Scope-Prefix must start with '/'.")
    try:
        crawler = WebsiteCrawler(timeout=settings.request_timeout)
        pages = crawler.crawl(seed_url, max_pages=max_pages, scope_prefix=scope_prefix)
        save_pages(settings.data_dir / "pages.jsonl", pages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Crawl failed: {exc}") from exc
    return {
        "seed_url": seed_url,
        "scope_prefix": scope_prefix,
        "max_pages": max_pages,
        "pages_crawled": len(pages),
        "page_urls": [page.url for page in pages],
    }


@app.post("/ingest")
def ingest_endpoint(
        x_collection: str | None = Header(default=None, alias="X-Collection"),
        x_rebuild: bool = Header(default=False, alias="X-Rebuild"),
) -> dict[str, object]:
    """Chunk crawled pages, embed them, and persist the Chroma vector index."""
    settings = _settings(collection=x_collection)
    pages_path = settings.data_dir / "pages.jsonl"
    if not pages_path.exists():
        raise HTTPException(status_code=409, detail="No crawl found. Call POST /crawl first.")
    try:
        from .indexer import ingest

        chunk_count, record = ingest(settings, rebuild=x_rebuild)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ingestion failed: {exc}") from exc
    return {"chunks_indexed": chunk_count, "usage": _usage_response(record)}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(
        request: QuestionRequest,
        x_collection: str | None = Header(default=None, alias="X-Collection"),
        x_retrieval_k: int | None = Header(default=None, alias="X-Retrieval-K"),
) -> AskResponse:
    """Answer a question using only the locally indexed website content."""
    settings = _settings(collection=x_collection, retrieval_k=x_retrieval_k)
    if not settings.persist_dir.exists():
        raise HTTPException(status_code=409, detail="No vector index found. Call POST /crawl and POST /ingest first.")
    try:
        from .agent import ask

        answer, record = ask(settings, request.question)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Question answering failed: {exc}") from exc
    return AskResponse(
        answer=answer.answer,
        enough_information=answer.enough_information,
        source_ids=answer.source_ids,
        source_urls=answer.source_urls,
        usage=_usage_response(record),
    )


@app.post("/evaluation")
def evaluation_endpoint(
        x_collection: str | None = Header(default=None, alias="X-Collection"),
        x_evaluation_limit: int | None = Header(default=None, alias="X-Evaluation-Limit"),
) -> dict[str, object]:
    """Run domain evaluation and return crawl, retrieval, grounding, and cost metrics."""
    settings = _settings(collection=x_collection)
    pages_path = settings.data_dir / "pages.jsonl"
    if not pages_path.exists():
        raise HTTPException(status_code=409, detail="No crawl found. Call POST /crawl first.")
    if not settings.persist_dir.exists():
        raise HTTPException(status_code=409, detail="No vector index found. Call POST /ingest first.")
    if x_evaluation_limit is not None and not 1 <= x_evaluation_limit <= 10:
        raise HTTPException(status_code=422, detail="X-Evaluation-Limit must be between 1 and 10.")
    try:
        from .crawler import load_pages
        from .evaluation import CASES, run_evaluation
        from .indexer import build_documents
        from .usage import load_usage

        pages = load_pages(pages_path)
        chunks = build_documents(settings)
        cases = CASES[:x_evaluation_limit] if x_evaluation_limit is not None else CASES
        results = run_evaluation(settings, cases)
        usage_records = load_usage(settings.data_dir / "usage.json")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Evaluation failed: {exc}") from exc

    answerable = [result for result in results if not result["unanswerable"]]
    unanswerable = [result for result in results if result["unanswerable"]]
    passed = sum(bool(result["passed_heuristic"]) for result in results)
    citation_coverage = (
        sum(bool(result["sources"]) for result in answerable) / len(answerable) if answerable else 0.0
    )
    abstention_rate = (
        sum(bool(result["passed_heuristic"]) for result in unanswerable) / len(unanswerable)
        if unanswerable
        else 0.0
    )
    ingestion_record = next(
        (record for record in usage_records if record.operation == "ingestion_embeddings"),
        UsageRecord(operation="ingestion_embeddings"),
    )
    query_totals = {
        "input_tokens": sum(int(result["input_tokens"]) for result in results),
        "output_tokens": sum(int(result["output_tokens"]) for result in results),
        "embedding_tokens": sum(int(result["embedding_tokens"]) for result in results),
        "estimated_cost_usd": round(sum(float(result["estimated_cost_usd"]) for result in results), 8),
    }
    total_content_characters = sum(len(page.text) for page in pages)
    return {
        "evaluation": {
            "passed": passed,
            "total": len(results),
            "heuristic_pass_rate": round(passed / len(results), 4) if results else 0.0,
            "answerable_citation_coverage": round(citation_coverage, 4),
            "unanswerable_abstention_rate": round(abstention_rate, 4),
        },
        "crawl_and_processing": {
            "pages_crawled": len(pages),
            "total_content_characters": total_content_characters,
            "average_content_characters": round(total_content_characters / len(pages), 2) if pages else 0.0,
            "chunks_indexed": len(chunks),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "usage_and_cost": {
            "ingestion": ingestion_record.to_dict(),
            "evaluation_queries": query_totals,
            "total_estimated_cost_usd": round(
                ingestion_record.estimated_cost_usd + query_totals["estimated_cost_usd"], 8
            ),
        },
        "results": results,
    }
