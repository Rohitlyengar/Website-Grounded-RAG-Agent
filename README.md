# Website-Grounded RAG Agent

This is a small FastAPI application that crawls a public website, builds a searchable vector index, and answers questions using only the indexed website content.

The default corpus is the official [Python 3 tutorial](https://docs.python.org/3/tutorial/). The crawler stays on the same host, is limited to the `/3/` path, and defaults to 20 pages.

## Architecture

```mermaid
flowchart LR
    A["POST /crawl"] --> B["WebsiteCrawler"]
    B --> C[("data/pages.jsonl")]
    C --> D["POST /ingest"]
    D --> E["Clean and chunk pages"]
    E --> F["OpenAI embeddings"]
    F --> G[("Chroma vector store")]
    G --> H["POST /ask"]
    H --> I["Retrieve top-k chunks"]
    I --> J["LangGraph retrieve and generate"]
    J --> K["Grounded answer validation"]
    K --> L["Answer, source URLs, usage, and cost"]
    C --> M["POST /evaluation"]
    G --> M
    M --> N["Domain metrics and per-question results"]
```

The main runtime flow is:

```text
POST /crawl → POST /ingest → POST /ask
                              └→ POST /evaluation
```

## Key technical decisions

- **Website:** Python’s official tutorial provides many linked, content-rich pages and stable public URLs.
- **Crawler:** `requests` and BeautifulSoup keep crawling simple and easy to understand. Pages are restricted to the same host and path prefix.
- **Chunking:** LangChain’s `RecursiveCharacterTextSplitter` creates overlapping chunks so answers can use nearby context.
- **Embeddings:** OpenAI `text-embedding-3-small` converts chunks and questions into vectors.
- **Vector database:** Chroma persists the local vector index under `data/chroma/`.
- **Workflow:** LangGraph connects two simple steps: retrieve relevant chunks, then generate an answer.
- **Grounding:** The model receives only retrieved website chunks. The application validates returned source IDs and abstains when citations are missing or unsupported.
- **API:** FastAPI exposes the crawl, ingestion, question-answering, and evaluation operations without requiring a frontend.
- **Cost tracking:** Token counts and estimated costs are included in ingestion, query, and evaluation responses. Prices are configurable in `.env`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate              # Linux/macOS/WSL
# .venv\Scripts\Activate.ps1          # Windows PowerShell
pip install -r requirements.txt
cp .env.example .env                   # Copy-Item .env.example .env on PowerShell
# edit .env and set OPENAI_API_KEY
```

If an existing environment reports `No module named distro`, run:

```bash
pip install -r requirements.txt
```

Do not commit or share `.env`; it contains your API key.

## Run the solution

Start the API from the repository root:

```bash
uvicorn website_rag.api:app --reload
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

Run the operations in this order.

### 1. Crawl

```bash
curl -X POST http://127.0.0.1:8000/crawl \
  -H 'X-Seed-URL: https://docs.python.org/3/tutorial/index.html' \
  -H 'X-Scope-Prefix: /3/' \
  -H 'X-Max-Pages: 20'
```

This saves cleaned pages to `data/pages.jsonl`.

Headers:

- `X-Seed-URL`: optional starting URL.
- `X-Scope-Prefix`: optional same-host path boundary.
- `X-Max-Pages`: optional crawl limit from 1 to 100.

### 2. Ingest

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'X-Collection: python-docs' \
  -H 'X-Rebuild: true'
```

This chunks the crawled pages, generates embeddings, and stores them in Chroma. The response includes the number of chunks and estimated ingestion cost.

### 3. Ask a question

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -H 'X-Collection: python-docs' \
  -H 'X-Retrieval-K: 5' \
  -d '{"question":"How do list comprehensions work?"}'
```

The response includes:

- The grounded answer.
- `enough_information`.
- Supporting source IDs and source URLs.
- Input, output, and embedding token estimates.
- Estimated query cost.

If the website does not contain enough information, the response is:

```text
I don't have enough information in the crawled website to answer that.
```

Usage records are also persisted in `data/usage.json`; ingestion and query responses are the API’s usage/cost reporting surface.

### 4. Run the evaluation

```bash
curl -X POST http://127.0.0.1:8000/evaluation \
  -H 'X-Collection: python-docs' \
  -H 'X-Evaluation-Limit: 10'
```

The evaluation endpoint reports:

- Pages crawled and extracted characters.
- Number of chunks indexed.
- Heuristic pass rate.
- Citation coverage for answerable questions.
- Abstention rate for unanswerable questions.
- Ingestion and evaluation-query token usage.
- Estimated costs.
- Per-question answers and sources.

The evaluation questions are stored in [evaluation/questions.json](evaluation/questions.json) and cover straightforward, paraphrased, multi-page, misleading, and unanswerable cases.

## Cost analysis

The default `.env.example` rates are:

| Model | Usage | Rate per 1M tokens |
|---|---|---:|
| `gpt-4o-mini` | Input | $0.15 |
| `gpt-4o-mini` | Output | $0.60 |
| `text-embedding-3-small` | Input embeddings | $0.02 |

These rates match the official [GPT-4o mini model pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini) and [text-embedding-3-small pricing](https://developers.openai.com/api/docs/models/text-embedding-3-small) checked on 2026-08-18. Update `.env` if provider pricing changes.

### Example query

Assume one typical query uses:

- 1,500 chat input tokens, including the question, instructions, and retrieved chunks.
- 100 chat output tokens.
- 20 embedding tokens for the question.

The estimated cost is:

```text
(1,500 / 1,000,000 × $0.15)
+ (100 / 1,000,000 × $0.60)
+ (20 / 1,000,000 × $0.02)
= $0.0002854 per query
```

Approximate query-only costs:

| Query volume | Estimated input tokens | Estimated output tokens | Estimated embedding tokens | Approximate cost |
|---:|---:|---:|---:|---:|
| 1 query | 1,500 | 100 | 20 | $0.00029 |
| 100 queries | 150,000 | 10,000 | 2,000 | $0.03 |
| 1,000 queries | 1,500,000 | 100,000 | 20,000 | $0.29 |
| 10,000 queries | 15,000,000 | 1,000,000 | 200,000 | $2.85 |

These figures exclude the one-time ingestion cost. Ingestion cost depends on the total number and size of chunks. The actual application reports ingestion and query usage in API responses and saves the records under `data/usage.json`.

## Evaluation interpretation

The evaluation is intentionally simple and transparent. An answerable case passes when it contains a citation and at least one expected keyword. An unanswerable case passes when the agent abstains and does not cite a source. This is useful for a college project and regression checks, but it is not a complete semantic judge.

## Known limitations

- The crawler skips non-HTML pages and pages with less than 300 extracted characters.
- JavaScript-rendered websites may not expose their content to `requests` and BeautifulSoup.
- Websites may block automated requests or have restrictive robots.txt files.
- Chroma is used as a local development vector store, not a production multi-user database.
- The answer is grounded through retrieval, prompting, structured output, and citation validation, but this is not a formal proof that every claim is correct.
- The cost analysis is approximate. Provider callbacks are used when available; otherwise the application estimates tokens with `tiktoken`.
- The API has no authentication, rate limiting, background jobs, or production deployment configuration.

## Simple project layout

```text
website_rag/           crawler, indexer, agent, API, and evaluation code
evaluation/            evaluation questions
tests/                 small tests
.env.example           configuration template
requirements.txt       dependencies
README.md              setup, architecture, run instructions, and cost analysis
```
