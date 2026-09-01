# Development Process

This page is a development log for **Open Knowledge Search**: why each piece exists, what was built in each phase, and the decisions that shaped the codebase.

The work so far covers **Phases 0–8** — from an empty repo to hybrid retrieval, a BGE reranker, a knowledge graph, Gemini RAG with citations and a grounding check, an evaluation harness, request monitoring, a Streamlit demo, and a full Docker Compose stack. CI/CD and load testing are still open.

---

## Contents

- [Roadmap](#roadmap)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Phase 0 — Foundation](#phase-0--foundation)
- [Phase 1 — Document ingestion](#phase-1--document-ingestion)
- [Phase 2 — Hybrid search](#phase-2--hybrid-search)
- [Phase 3 — Neural reranking](#phase-3--neural-reranking)
- [Phase 4 — Query understanding](#phase-4--query-understanding)
- [Phase 5 — Knowledge graph](#phase-5--knowledge-graph)
- [Phase 6 — RAG with Gemini and BGE](#phase-6--rag-with-gemini-and-bge)
- [Code review — bugs that showed up](#code-review--bugs-that-showed-up)
- [Unit tests](#unit-tests)
- [Phase 7 — Evaluation and monitoring](#phase-7--evaluation-and-monitoring)
- [Phase 8 — Answer quality, UI, and Docker](#phase-8--answer-quality-ui-and-docker)
- [What's next](#whats-next)
- [Lessons and pitfalls](#lessons-and-pitfalls)

---

## Roadmap

| Phase | Focus | Status |
|-------|--------|--------|
| **0** | Project skeleton, Docker Compose, database models | Done |
| **1** | Document ingestion — parse, chunk, embed, store | Done |
| **2** | Keyword search (BM25 via PostgreSQL FTS) + vector search (pgvector) | Done |
| **3** | Hybrid retrieval (RRF) + cross-encoder reranking | Done |
| **4** | Query understanding — intent classification and entity extraction | Done |
| **5** | Knowledge graph — entity/relation extraction and graph traversal | Done |
| **6** | RAG pipeline — Gemini embeddings, BGE reranker, Gemini answers + citations | Done |
| **7** | Evaluation (Recall / MRR / nDCG) + request monitoring | Done |
| **8** | Citations, grounding check, Streamlit UI, full Docker stack | Done |
| **9** | CI/CD, load testing, production hardening | Planned |

```mermaid
flowchart LR
    A[Documents] --> B[Ingestion]
    B --> C[(PostgreSQL + pgvector)]
    B --> D[(Entities & Relations)]
    E[User query] --> F[Query understanding]
    F --> G[Hybrid search]
    C --> G
    G --> H[RRF fusion]
    H --> I[BGE rerank]
    D --> J[Graph traversal]
    F --> J
    I --> K[Context builder]
    J --> K
    K --> L[Gemini]
    L --> M[Answer + citations]
    M --> N[Grounding check]
    N --> O[Streamlit UI]
    G --> P[Eval runner]
    O --> Q[JSON request logs]
```

---

## Tech stack

Chosen for a local, portfolio-scale system that still looks like production architecture.

| Layer | Choice | Why |
|-------|--------|-----|
| Language | Python 3.11+ | Async ecosystem, ML libraries |
| API | FastAPI + Uvicorn | Simple, typed, auto OpenAPI |
| Database | PostgreSQL 16 + pgvector | One store for rows, full-text, and vectors |
| Cache | Redis 7 | Optional search/answer cache |
| UI | Streamlit | Demo front-end against `/answer` |
| Monitoring | JSON request logs (FastAPI middleware) | Latency and status per path |
| Containers | Docker Compose (Postgres, Redis, API, UI) | One-command demo |
| ORM | SQLAlchemy + psycopg2 | Models map cleanly onto Postgres types |
| Settings | Pydantic v2 / pydantic-settings | Typed config from `.env` |
| Embeddings | Gemini `gemini-embedding-001` (768-d) | Replaced local MiniLM; better quality, API-backed |
| Reranking | `BAAI/bge-reranker-v2-m3` | Stronger multilingual cross-encoder than MiniLM |
| Generation | Gemini `gemini-3.5-flash` | Fast RAG answers with citations |
| NLP | spaCy `en_core_web_sm` | Entities, noun chunks, dependency parse |
| Graph | NetworkX (in-memory) + Postgres tables | Persist first, traverse later |

---

## Repository layout

A monorepo, filled in phase by phase:

```
open-knowledge-search/
├── api/                  # FastAPI endpoints
├── ingestion/            # Parsers, chunkers, embedding generation
├── storage/              # Database models, session, repositories
├── retrieval/            # BM25, vector, hybrid, reranking
├── query/                # Intent classification, entity extraction
├── knowledge_graph/      # Entity/relation extraction, graph helpers
├── generation/           # Context builder, LLM integration   (planned)
├── evaluation/           # Metrics, datasets, experiment runner (planned)
├── monitoring/           # Prometheus, logging                 (planned)
├── scripts/              # init_db and other one-off tools
├── tests/
├── data/                 # Sample .txt / .md documents
├── docker-compose.yml
├── pyproject.toml
├── run_ingestion.py
├── .env.example
└── README.md
```

---

## Phase 0 — Foundation

**Goal:** a runnable skeleton — Docker services, SQLAlchemy models, and a way to create tables — before any retrieval logic.

### Docker Compose

PostgreSQL with pgvector and Redis, both local:

```yaml
version: "3.8"
services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: knowledge
      POSTGRES_PASSWORD: knowledge
      POSTGRES_DB: knowledge
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

  redis:
    image: redis:7
    ports:
      - "6379:6379"

volumes:
  pgdata:
```

Credentials live in `.env`; Compose is only the local default.

### Database models

Two tables to start: `documents` (the source file) and `document_chunks` (the searchable unit). Embeddings are 384-dimensional to match MiniLM.

```python
# storage/models.py
from datetime import datetime
import uuid

from sqlalchemy import Column, String, Integer, DateTime, Text, ForeignKey
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector

Base = declarative_base()


class Document(Base):
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String, nullable=False)
    source = Column(String)           # file path or URL
    source_type = Column(String)      # "file", "url", "github", …
    version = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    extra = Column("metadata", JSONB, default=dict)


class Chunk(Base):
    __tablename__ = "document_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"))
    content = Column(Text, nullable=False)
    position = Column(Integer)        # order within the document
    embedding = Column(Vector(384))
    extra = Column("metadata", JSONB, default=dict)
```

> **Note:** `metadata` is a reserved name on SQLAlchemy declarative models, so the Python attribute is `extra` mapped to the `metadata` JSONB column.

### Session and schema init

Ingestion started **synchronous** (simpler scripts). The API can grow an async session later.

```python
# storage/database.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

DATABASE_URL = "postgresql://knowledge:knowledge@localhost:5432/knowledge"

engine = create_engine(DATABASE_URL, echo=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Session:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

```python
# scripts/init_db.py
from sqlalchemy import text
from storage.database import engine
from storage.models import Base


def init_db(drop: bool = False):
    if drop:
        Base.metadata.drop_all(bind=engine)
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit()
    Base.metadata.create_all(bind=engine)
    print("Database initialized.")


if __name__ == "__main__":
    init_db()
```

### Decisions in this phase

- **One database, not two.** pgvector keeps documents, BM25, and embeddings in Postgres. No separate vector DB to operate.
- **Sync first.** Ingestion is a batch script; async would have added complexity without helping the first milestone.
- **UUIDs everywhere.** Documents, chunks, later entities — stable IDs that don't leak sequence numbers.

---

## Phase 1 — Document ingestion

**Goal:** turn a folder of `.txt` / `.md` files into chunked, embedded rows in Postgres.

### Pipeline

1. Read each file (UTF-8, with a latin-1 fallback).
2. Split on whitespace into a **fixed-size sliding window** — 512 tokens, 50-token overlap.
3. Insert a `Document` row (`title` = filename stem, `source` = absolute path, `source_type` = `"file"`).
4. Embed each chunk with `all-MiniLM-L6-v2` and insert a `Chunk`.

Whitespace tokenisation is good enough at this stage; `tiktoken` can replace it later if we need model-accurate counts.

```python
# ingestion/pipeline.py
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from sentence_transformers import SentenceTransformer

from storage.database import SessionLocal
from storage.models import Document, Chunk

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def read_file_content(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1", errors="ignore")


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def ingest_file(file_path: Path) -> None:
    content = read_file_content(file_path)
    chunks = chunk_text(content)

    db = SessionLocal()
    try:
        doc = Document(
            title=file_path.stem,
            source=str(file_path.resolve()),
            source_type="file",
            created_at=datetime.now(timezone.utc),
        )
        db.add(doc)
        db.flush()

        for pos, chunk_body in enumerate(chunks):
            embedding_vector = embedder.encode(chunk_body).tolist()
            db.add(
                Chunk(
                    document_id=doc.id,
                    content=chunk_body,
                    position=pos,
                    embedding=embedding_vector,
                )
            )

        db.commit()
        print(f"Ingested {file_path.name} -> {len(chunks)} chunks")
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def ingest_directory(data_dir: str) -> None:
    root = Path(data_dir)
    for pattern in ("*.txt", "*.md"):
        for file_path in root.glob(pattern):
            ingest_file(file_path)
```

Entry point:

```python
# run_ingestion.py
import sys
from ingestion.pipeline import ingest_directory

if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    ingest_directory(data_dir)
```

### How we ran it

```bash
docker compose up -d
pip install -r requirements.txt
python scripts/init_db.py
python run_ingestion.py data/
```

Sanity check:

```sql
SELECT COUNT(*) FROM documents;
SELECT COUNT(*) FROM document_chunks;
SELECT id, content, embedding[1:5] FROM document_chunks LIMIT 3;
```

### Decisions in this phase

- **Chunk at ~512 words with overlap** so adjacent windows share context and retrieval doesn't miss a sentence that straddles a boundary.
- **Load the embedding model once** at import time; don't reload per file.
- **Flush the document before chunks** so `document_id` is available without a full commit.

---

## Phase 2 — Hybrid search

**Goal:** a `/search` API that fuses **lexical** (Postgres full-text / BM25-like) and **semantic** (pgvector cosine) retrieval with Reciprocal Rank Fusion.

### Schema change: `tsvector`

Each chunk gained a `tsv` column and a GIN index:

```python
from sqlalchemy import Index
from sqlalchemy.dialects.postgresql import TSVECTOR

class Chunk(Base):
    __tablename__ = "document_chunks"
    # ... existing columns ...
    tsv = Column(TSVECTOR, nullable=True)

    __table_args__ = (
        Index("idx_chunk_tsv", "tsv", postgresql_using="gin"),
        )
```

On ingest, `tsv` is filled with `to_tsvector('english', content)` so we don't need a trigger yet:

```python
from sqlalchemy import func

tsv = func.to_tsvector("english", chunk_body)
chunk = Chunk(..., tsv=tsv)
```

Early sample data was cheap to rebuild, so the schema was dropped and recreated rather than migrated:

```sql
DROP TABLE IF EXISTS document_chunks, documents CASCADE;
```

### BM25-style search

Postgres `ts_rank` over a GIN-indexed `tsvector` is a practical BM25 stand-in.

```python
# retrieval/search.py
from sqlalchemy import text
from storage.database import SessionLocal


def bm25_search(query: str, limit: int = 10):
    db = SessionLocal()
    try:
        tsquery = " & ".join(query.split())
        stmt = text("""
            SELECT id, content, document_id,
                   ts_rank(tsv, to_tsquery('english', :tsquery)) AS rank
            FROM document_chunks
            WHERE tsv @@ to_tsquery('english', :tsquery)
            ORDER BY rank DESC
            LIMIT :limit
        """)
        rows = db.execute(stmt, {"tsquery": tsquery, "limit": limit}).fetchall()
        return [
            {"id": r[0], "content": r[1], "doc_id": r[2], "score": r[3]}
            for r in rows
        ]
    finally:
        db.close()
```

The query is currently AND-joined (`word1 & word2`). That is strict; later we can switch to `websearch_to_tsquery` or OR for recall.

### Vector search

Cosine distance via pgvector's `<=>` operator. Similarity is reported as `1 - distance`.

```python
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def vector_search(query: str, limit: int = 10):
    db = SessionLocal()
    try:
        query_vec = embedder.encode(query).tolist()
        stmt = text("""
            SELECT id, content, document_id,
                   1 - (embedding <=> :query_vec) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> :query_vec
            LIMIT :limit
        """)
        rows = db.execute(stmt, {"query_vec": query_vec, "limit": limit}).fetchall()
        return [
            {"id": r[0], "content": r[1], "doc_id": r[2], "score": r[3]}
            for r in rows
        ]
    finally:
        db.close()
```

### Reciprocal Rank Fusion

RRF does not require calibrated scores. Each list contributes `1 / (k + rank)` with `k = 60` (the Cormack–Clarke–Buettcher default).

```python
def reciprocal_rank_fusion(results_lists, k=60):
    scores = {}
    by_id = {}
    for results in results_lists:
        for rank, item in enumerate(results, start=1):
            item_id = item["id"]
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(item_id, item)

    return [
        {**by_id[item_id], "fusion_score": score}
        for item_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]


def hybrid_search(query: str, limit: int = 10):
    bm25_results = bm25_search(query, limit=20)
    vec_results = vector_search(query, limit=20)
    fused = reciprocal_rank_fusion([bm25_results, vec_results], k=60)
    return fused[:limit]
```

We over-retrieve (20 from each side) so fusion has enough candidates before the final cut.

### FastAPI endpoint

```python
# api/main.py
from fastapi import FastAPI, Query
from retrieval.search import hybrid_search

app = FastAPI(title="Open Knowledge Search")


@app.get("/search")
def search(query: str = Query(..., min_length=1), limit: int = 10):
    results = hybrid_search(query, limit)
    return {"query": query, "results": results}
```

```bash
uvicorn api.main:app --reload
# GET /search?query=grift%20economy
```

### Decisions in this phase

- **RRF over weighted score sums.** BM25 ranks and cosine similarities live on different scales; fusion by rank avoids hand-tuned weights.
- **Raw SQL for retrieval.** `ts_rank`, `@@`, and `<=>` are clearer as SQL than as ORM expressions at this stage.
- **Over-retrieve, then cut.** Fusion quality depends on having both lists deep enough.

---

## Phase 3 — Neural reranking

**Goal:** take the fused candidate list and re-score it with a **cross-encoder**, which jointly encodes `(query, passage)` and is much stronger at ranking than a bi-encoder.

### Why a second model

| Stage | Model | Role |
|-------|--------|------|
| Retrieval | MiniLM bi-encoder + BM25 | Fast, recall-oriented, independent encodings |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Slow, precision-oriented, sees query and passage together |

The cross-encoder is too expensive to run over the whole corpus, so it only sees the fused shortlist.

`sentence-transformers` already ships `CrossEncoder`; no extra package.

```python
# retrieval/reranking.py
from typing import Dict, List

from sentence_transformers import CrossEncoder

_reranker = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def rerank(query: str, candidates: List[Dict], top_k: int = 10) -> List[Dict]:
    if not candidates:
        return []

    model = get_reranker()
    pairs = [(query, cand["content"]) for cand in candidates]
    scores = model.predict(pairs)

    for cand, score in zip(candidates, scores):
        cand["rerank_score"] = float(score)

    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
```

### Wiring it into hybrid search

Retrieve 50 from each channel, fuse, then rerank down to `limit`:

```python
from retrieval.reranking import rerank


def hybrid_search(query: str, limit: int = 10, use_reranker: bool = True):
    bm25_results = bm25_search(query, limit=50)
    vec_results = vector_search(query, limit=50)
    fused = reciprocal_rank_fusion([bm25_results, vec_results], k=60)

    if use_reranker:
        return rerank(query, fused, top_k=limit)
    return fused[:limit]
```

The first download of the cross-encoder is ~400 MB. CPU inference is acceptable for tens of candidates; 100+ starts to feel slow, so the fused list is the cap.

### Decisions in this phase

- **Lazy-load the reranker** so importing `search` doesn't pull a 400 MB model unless ranking actually runs.
- **Keep a `use_reranker` flag** so we can A/B the fused order against the reranked order.
- **MiniLM, not TinyBERT.** TinyBERT would be faster; MiniLM is the better quality/speed trade-off for a demo.

---

## Phase 4 — Query understanding

**Goal:** inspect the query *before* retrieval — classify intent and extract entities — so later stages can change strategy (graph for multi-hop, extra lexical weight for comparisons, and so on).

### Why this layer exists

| Intent | Example | What retrieval should do differently |
|--------|---------|--------------------------------------|
| `factual` | “How does X work?” | Standard hybrid search |
| `comparison` | “Difference between X and Y?” | Prefer passages that mention **both** entities |
| `definition` | “What is X?” | Short, definitional chunks |
| `troubleshooting` | “Why does X fail?” | Error / failure language |
| `multi-hop` | “Which component does X to do Y?” | Graph traversal + retrieval |
| `exploration` | “Tell me about X” | Broader recall |

A rule-based classifier is enough until there is labelled query data for a BERT head.

### spaCy pipeline

```bash
pip install spacy
python -m spacy download en_core_web_sm
```

```python
# query/understanding.py
from typing import Dict, List

import spacy

nlp = spacy.load("en_core_web_sm")

INTENT_KEYWORDS = {
    "comparison": ["difference", "compare", "versus", "vs", "contrast"],
    "definition": ["what is", "define", "meaning", "what does", "explain"],
    "troubleshooting": ["why", "error", "fail", "problem", "issue", "not working"],
    "multi-hop": ["which", "how does", "what causes", "lead to", "result in"],
}


def extract_entities(query: str) -> List[Dict]:
    doc = nlp(query)
    entities = [
        {"text": ent.text, "label": ent.label_}
        for ent in doc.ents
    ]
    for chunk in doc.noun_chunks:
        if not any(chunk.text == e["text"] for e in entities):
            entities.append({"text": chunk.text, "label": "CONCEPT"})
    return entities


def classify_intent(query: str) -> str:
    query_lower = query.lower()
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(kw in query_lower for kw in keywords):
            return intent
    if query_lower.startswith(("what", "how", "why", "when", "where")):
        return "factual"
    return "exploration"


def analyze_query(query: str) -> Dict:
    doc = nlp(query)
    return {
        "original_query": query,
        "intent": classify_intent(query),
        "entities": extract_entities(query),
        "tokens": [
            token.text
            for token in doc
            if not token.is_stop and not token.is_punct
        ],
    }
```

Named entities (ORG, PERSON, PRODUCT, …) come from spaCy; leftover noun chunks are tagged `CONCEPT` so technical terms that aren't in the NER inventory still surface.

### API response

The first integration only **exposes** analysis. Strategy changes (boosting, graph) wait until the graph exists.

```python
from query.understanding import analyze_query
from retrieval.search import hybrid_search


@app.get("/search")
def search(query: str = Query(..., min_length=1), limit: int = 10):
    analysis = analyze_query(query)
    results = hybrid_search(query, limit)
    return {
        "query": query,
        "analysis": analysis,
        "results": results,
    }
```

Queries used while checking this layer:

- “How does the grift economy work?”
- “Difference between Bitcoin and Ethereum?”
- “Why does my pod fail?”
- “Which components are responsible for scheduling?”

### Decisions in this phase

- **Rules before a trained classifier.** Keyword patterns are transparent and easy to extend.
- **Return analysis even if retrieval ignores it.** Makes the layer visible in the API and easy to debug.
- **Noun chunks fill NER gaps.** Domain jargon rarely has a PERSON/ORG label.

---

## Phase 5 — Knowledge graph

**Goal:** structured relations between concepts (`PostgreSQL —implements→ MVCC`) so multi-hop questions can follow a path instead of hoping a single chunk contains the whole answer.

Started with **Postgres tables for persistence** and **NetworkX in memory** for traversal. No Neo4j yet.

### New tables

```python
class Entity(Base):
    __tablename__ = "entities"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String, nullable=False, unique=True)  # normalized
    type = Column(String)  # PERSON, ORG, CONCEPT, TECHNOLOGY, …
    extra = Column("metadata", JSONB, default=dict)


class Relationship(Base):
    __tablename__ = "relationships"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_id = Column(UUID(as_uuid=True), ForeignKey("entities.id"))
    target_id = Column(UUID(as_uuid=True), ForeignKey("entities.id"))
    relation_type = Column(String)  # implements, uses, part_of, …
    source_chunk_id = Column(UUID(as_uuid=True), ForeignKey("document_chunks.id"))
    extra = Column("metadata", JSONB, default=dict)
```

### Extraction

spaCy NER + noun chunks for nodes; a simple **subject–verb–object** walk of the dependency tree for edges.

```python
# knowledge_graph/extraction.py
from typing import Dict, List, Tuple

import spacy

nlp = spacy.load("en_core_web_sm")


def extract_entities_and_relations(text: str) -> Tuple[List[Dict], List[Dict]]:
    doc = nlp(text)

    entities = [{"name": ent.text, "type": ent.label_} for ent in doc.ents]
    for chunk in doc.noun_chunks:
        if not any(e["name"] == chunk.text for e in entities):
            entities.append({"name": chunk.text, "type": "CONCEPT"})

    relations = []
    for token in doc:
        if token.dep_ in ("nsubj", "nsubjpass") and token.head.pos_ == "VERB":
            subject = token.text
            verb = token.head.lemma_
            for child in token.head.children:
                if child.dep_ in ("dobj", "attr", "prep"):
                    relations.append({
                        "source": subject,
                        "relation": verb,
                        "target": child.text,
                    })
                    break
    return entities, relations
```

Examples this pattern is meant to catch:

- “PostgreSQL **implements** MVCC” → `(PostgreSQL, implements, MVCC)`
- “Kubernetes **uses** etcd” → `(Kubernetes, uses, etcd)`

It is noisy. That is expected; a dedicated relation model can replace it later.

### Ingestion hook

Extract **after** the chunk is flushed so `chunk.id` exists for `source_chunk_id`. Entities are deduplicated by name.

```python
from knowledge_graph.extraction import extract_entities_and_relations
from storage.models import Entity, Relationship


# inside ingest_file, per chunk:
db.add(chunk)
db.flush()  # chunk.id is now available

entities_list, relations_list = extract_entities_and_relations(chunk_body)

name_to_entity = {}
for ent in entities_list:
    existing = db.query(Entity).filter(Entity.name == ent["name"]).first()
    if existing is None:
        existing = Entity(name=ent["name"], type=ent["type"])
        db.add(existing)
        db.flush()
    name_to_entity[ent["name"]] = existing

for rel in relations_list:
    src = name_to_entity.get(rel["source"]) or (
        db.query(Entity).filter(Entity.name == rel["source"]).first()
    )
    tgt = name_to_entity.get(rel["target"]) or (
        db.query(Entity).filter(Entity.name == rel["target"]).first()
    )
    if src and tgt:
        db.add(
            Relationship(
                source_id=src.id,
                target_id=tgt.id,
                relation_type=rel["relation"],
                source_chunk_id=chunk.id,
            )
        )
```

Relations are stored **per chunk**. Merging equivalent edges across chunks is a later cleanup.

### Neighbour lookup

```python
# knowledge_graph/graph.py
from storage.database import SessionLocal
from storage.models import Entity, Relationship


def get_related_entities(entity_name: str, relation_type: str | None = None):
    db = SessionLocal()
    try:
        entity = db.query(Entity).filter(Entity.name == entity_name).first()
        if entity is None:
            return []

        query = db.query(Relationship).filter(
            (Relationship.source_id == entity.id)
            | (Relationship.target_id == entity.id)
        )
        if relation_type:
            query = query.filter(Relationship.relation_type == relation_type)

        result = []
        for rel in query.all():
            other_id = rel.target_id if rel.source_id == entity.id else rel.source_id
            other = db.query(Entity).filter(Entity.id == other_id).first()
            if other:
                result.append({"entity": other.name, "relation": rel.relation_type})
        return result
    finally:
        db.close()
```

A `/graph/entity/{name}` endpoint exposes neighbours for inspection. Multi-hop BFS via NetworkX (load edges from Postgres, then search) is the next increment, along with boosting retrieval when intent is `multi-hop`.

### Decisions in this phase

- **Postgres before Neo4j.** Same operational story as vectors: one database until graph query load actually demands a graph DB.
- **Normalize on `name` uniqueness.** Case and punctuation still need a dedicated normalizer (lowercase, strip punctuation) so “PostgreSQL” and “postgresql” don't fork.
- **Keep the provenance chunk.** `source_chunk_id` lets us cite *why* an edge exists.

---

## Phase 6 — RAG with Gemini and BGE

**Goal:** turn retrieved chunks into an **answer with citations**. Swap the local MiniLM embedder for Gemini embeddings, swap the MiniLM reranker for BGE, and call Gemini Flash to generate grounded answers.

This is also the first phase that needs a **secret**: `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/), loaded from `.env`.

### Model swap

| Role | Phase 3 | Phase 6 |
|------|---------|---------|
| Embeddings | `all-MiniLM-L6-v2` (384-d, local) | `gemini-embedding-001` (768-d, API) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `BAAI/bge-reranker-v2-m3` |
| Generator | — | `gemini-3.5-flash` |

`gemini-embedding-001` defaults to 3072 dimensions and supports Matryoshka truncation. We request **768** so the pgvector column stays small without a large quality drop. The older `models/embedding-001` (natively 768-d) and `gemini-1.5-flash` are retired; those IDs showed up in early drafts and were corrected (see [code review](#code-review--bugs-that-showed-up)).

Changing vector width is a breaking schema change: drop tables, recreate, re-ingest. Sample data is still cheap enough that we have not introduced Alembic.

### Dependencies

```txt
sqlalchemy
fastapi
uvicorn
pydantic
pgvector
sentence_transformers
python-dotenv
psycopg2-binary
spacy
google-generativeai
transformers
pytest
pytest-mock
```

`sentence_transformers` still loads the BGE cross-encoder; `transformers` comes along for the ride. `psycopg2` and `psycopg2-binary` should not both be pinned — binary is enough locally.

### Embedding column: 384 → 768

```python
# storage/models.py
class Chunk(Base):
    # ...
    embedding = Column(Vector(768))
```

```bash
python scripts/init_db.py   # drop + create after the column change
python run_ingestion.py data/
```

### Gemini embeddings

A dedicated module so ingestion and query-time search share one client:

```python
# ingestion/embeddings.py
import os
from typing import List

import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIM = 768


def get_embedding(text: str, task_type: str = "retrieval_document") -> List[float]:
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=text,
        task_type=task_type,
        output_dimensionality=EMBED_DIM,
    )
    return result["embedding"]
```

- Documents use `task_type="retrieval_document"`.
- Queries use `task_type="retrieval_query"` so the two sides of the bi-encoder actually match.

Ingestion no longer imports `SentenceTransformer`. Inside the chunk loop:

```python
from ingestion.embeddings import get_embedding

embedding_vector = get_embedding(chunk_text, task_type="retrieval_document")
```

Vector search uses the same helper:

```python
query_vec = get_embedding(query, task_type="retrieval_query")
```

pgvector's `<=>` operator is unchanged; only the dimension and the string binding of the vector changed (see bug 2 below).

### BGE reranker

The `rerank()` function is untouched. Only the model id changes, still lazy-loaded:

```python
# retrieval/reranking.py
from sentence_transformers import CrossEncoder

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
    return _reranker
```

First download is larger than MiniLM. CPU inference on ~50 fused candidates is still acceptable.

### LLM provider

```python
# generation/llm.py
import os
from typing import Dict, List

import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash"


def generate_answer(query: str, context: str, citations: List[Dict]) -> str:
    model = genai.GenerativeModel(MODEL_NAME)
    prompt = f"""
You are a knowledgeable assistant. Answer the question based solely on the provided context.
If the context doesn't contain the answer, say "I don't have enough information."

Context:
{context}

Question: {query}

Provide a concise answer and list your sources (citations) at the end.
"""
    response = model.generate_content(prompt)
    return response.text
```

The prompt is deliberately strict: **no answer outside the retrieved context**. Citations are currently the raw retrieved chunks; parsing `[1]`-style markers out of the model text is a later refinement.

### Context builder and RAG pipeline

```python
# generation/rag.py
from typing import Dict, List

from generation.llm import generate_answer
from retrieval.search import hybrid_search


def build_context(results: List[Dict], max_tokens: int = 3000) -> str:
    """Concatenate numbered chunks. Token capping is still a stub (see bug 5)."""
    parts = []
    for i, res in enumerate(results, start=1):
        parts.append(f"[{i}] {res['content']}")
    return "\n\n".join(parts)


def answer_query(query: str, limit: int = 5) -> Dict:
    results = hybrid_search(query, limit=limit)
    context = build_context(results)
    answer = generate_answer(query, context, results)
    return {
        "query": query,
        "answer": answer,
        "citations": results,
    }
```

`/answer` takes a JSON body, not query-string parameters:

```python
# api/main.py
from pydantic import BaseModel

from generation.rag import answer_query


class AnswerRequest(BaseModel):
    query: str
    limit: int = 5


@app.post("/answer")
def answer(req: AnswerRequest):
    return answer_query(req.query, req.limit)
```

```bash
curl -X POST http://localhost:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"query": "How does PostgreSQL implement MVCC?", "limit": 5}'
```

### How we ran it

1. Add `google-generativeai` (and `pytest` / `pytest-mock`) to `requirements.txt`, reinstall.
2. Put `GEMINI_API_KEY=...` in `.env` (never commit it).
3. Change `Vector(384)` → `Vector(768)`, drop and recreate tables.
4. Point ingestion and vector search at `get_embedding`.
5. Point the reranker at BGE.
6. Add `generation/llm.py`, `generation/rag.py`, and `POST /answer`.
7. Re-ingest `data/`.
8. Hit `/answer` with a real query.

### Decisions in this phase

- **API embeddings over local MiniLM.** Quality jump is worth the key and the latency; the old model stays in git history if we need an offline mode.
- **768-d, not 3072.** Plenty for this corpus; keeps the `vector` column and indexes smaller.
- **Same embedder for ingest and query**, with the matching `task_type`. Mixing MiniLM rows with Gemini rows would silently break cosine search.
- **BGE v2-m3 over MiniLM reranker.** Multilingual, stronger on MS MARCO-style pairs; the `rerank()` contract did not change.
- **Flash, not Pro.** RAG answers are short and grounded; latency and cost matter more than extra reasoning.
- **Refuse when the context is empty.** The prompt tells the model to say it does not know rather than hallucinate.

---

## Code review — bugs that showed up

The first RAG wiring compiled and still did the wrong thing. These are the defects we actually hit, and the fixes that landed.

### 1. `generation/context_builder.py` — empty tiktoken model

`tiktoken.encoding_for_model("")` is invalid. The file was unused: `build_context` already lives in `rag.py`. **Deleted** `context_builder.py`. Token accounting, if we need it, belongs next to `build_context`.

### 2. Vector search bound a Python list, not a vector

`query_vec_str` was computed and then ignored. `execute(..., {"query_vec": query_vec})` sent a Python list; Postgres wants a vector literal such as `'[0.1,0.2,...]'`.

```python
def vector_search(query: str, limit: int = 10):
    db = SessionLocal()
    try:
        query_vec = get_embedding(query, task_type="retrieval_query")
        query_vec_str = "[" + ",".join(str(x) for x in query_vec) + "]"
        stmt = text("""
            SELECT id, content, document_id,
                   1 - (embedding <=> CAST(:query_vec AS vector)) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> CAST(:query_vec AS vector)
            LIMIT :limit
        """)
        rows = db.execute(
            stmt, {"query_vec": query_vec_str, "limit": limit}
        ).fetchall()
        return [
            {"id": r[0], "content": r[1], "doc_id": r[2], "score": r[3]}
            for r in rows
        ]
    finally:
        db.close()
```

### 3. Ingestion — name shadowing and a missing flush

Two bugs in the same loop:

- The loop variable `chunk` (a `str`) was overwritten by `chunk = Chunk(...)`. `extract_entities_and_relations(chunk)` then received an ORM object, not text.
- `source_chunk_id=chunk.id` ran **before** `flush()`, so the FK was `None`.

```python
for pos, chunk_text in enumerate(chunks):
    embedding_vector = get_embedding(chunk_text)
    tsv = func.to_tsvector("english", chunk_text)
    chunk_obj = Chunk(
        document_id=doc.id,
        content=chunk_text,
        position=pos,
        embedding=embedding_vector,
        tsv=tsv,
    )
    db.add(chunk_obj)
    db.flush()  # chunk_obj.id is now assigned

    entities_list, relations_list = extract_entities_and_relations(chunk_text)

    for ent in entities_list:
        existing = db.query(Entity).filter(Entity.name == ent["name"]).first()
        if existing is None:
            existing = Entity(name=ent["name"], type=ent["type"])
            db.add(existing)
            db.flush()

    for rel in relations_list:
        src = db.query(Entity).filter(Entity.name == rel["source"]).first()
        tgt = db.query(Entity).filter(Entity.name == rel["target"]).first()
        if src and tgt:
            db.add(
                Relationship(
                    source_id=src.id,
                    target_id=tgt.id,
                    relation_type=rel["relation"],
                    source_chunk_id=chunk_obj.id,
                )
            )
```

Flush-per-chunk is slower than a bulk insert. Fine until the corpus grows.

### 4. `POST /answer` used query parameters

`@app.post("/answer")` with `query: str = Query(...)` works but is the wrong shape for a POST. Switched to a Pydantic body (`AnswerRequest`) as shown above.

### 5. `build_context` ignored `max_tokens`

The argument existed and did nothing, so a large `limit` can blow Gemini's context window. Left as a known stub: either count with `tiktoken` (`cl100k_base` is a reasonable proxy) or truncate on character budget. Not blocking for five short chunks.

### 6. Smaller defects

| Location | Bug | Fix |
|----------|-----|-----|
| `Relationship.custom_metadata` | `default=True` (a boolean) | `default=dict` |
| `generation/llm.py` | `gemini-2.5-flash` / `gemini-1.5-flash` (retired or wrong id) | `gemini-3.5-flash` |
| Embeddings | `models/embedding-001` (retired Oct 2025) | `models/gemini-embedding-001` at 768-d |
| Secrets | no `.env` | `GEMINI_API_KEY` via python-dotenv; `.env` stays gitignored |

---

## Unit tests

External services (Postgres, Gemini, BGE weights, spaCy) are mocked where a unit test should not pay for them. Install:

```bash
pip install pytest pytest-mock
pytest
```

### `tests/test_ingestion.py`

```python
from ingestion.pipeline import chunk_text


def test_chunk_text():
    text = " ".join(["word"] * 1000)
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert chunks[1].startswith("word")
```

### `tests/test_embeddings.py`

```python
from unittest.mock import MagicMock, patch

from ingestion.embeddings import get_embedding


@patch("ingestion.embeddings.genai")
def test_get_embedding(mock_genai):
    mock_genai.embed_content.return_value = {"embedding": [0.1] * 768}
    emb = get_embedding("test")
    assert isinstance(emb, list)
    assert len(emb) == 768
```

### `tests/test_retrieval.py`

```python
from retrieval.search import reciprocal_rank_fusion


def test_rrf():
    results1 = [{"id": "a", "score": 0.9}, {"id": "b", "score": 0.8}]
    results2 = [{"id": "b", "score": 0.9}, {"id": "c", "score": 0.7}]
    fused = reciprocal_rank_fusion([results1, results2], k=60)
    assert [item["id"] for item in fused] == ["b", "a", "c"]
    assert "fusion_score" in fused[0]
```

`"b"` appears in both lists, so RRF ranks it first.

### `tests/test_reranking.py`

```python
from unittest.mock import MagicMock, patch

from retrieval.reranking import rerank


@patch("retrieval.reranking.get_reranker")
def test_rerank(mock_get_reranker):
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.9, 0.3, 0.7]
    mock_get_reranker.return_value = mock_model

    candidates = [
        {"id": "1", "content": "foo"},
        {"id": "2", "content": "bar"},
        {"id": "3", "content": "baz"},
    ]
    result = rerank("query", candidates, top_k=2)
    assert len(result) == 2
    assert result[0]["id"] == "1"
    assert "rerank_score" in result[0]
```

### `tests/test_query.py`

```python
from query.understanding import classify_intent, extract_entities


def test_classify_intent():
    assert classify_intent("difference between A and B") == "comparison"
    assert classify_intent("what is X?") == "definition"
    assert classify_intent("why does X fail?") == "troubleshooting"
    assert classify_intent("how does X work?") == "factual"
    assert classify_intent("tell me about X") == "exploration"


def test_extract_entities():
    entities = extract_entities("Apple is a company in California.")
    assert len(entities) > 0
```

spaCy labels are not asserted — they drift with model versions. Presence is enough for a unit test; CI needs `en_core_web_sm` installed.

### `tests/test_graph.py`

```python
from knowledge_graph.extraction import extract_entities_and_relations


def test_extract_entities_and_relations():
    text = "PostgreSQL implements MVCC."
    entities, relations = extract_entities_and_relations(text)
    names = [e["name"] for e in entities]
    assert "PostgreSQL" in names
    assert len(relations) > 0
    rel = relations[0]
    assert rel["source"] == "PostgreSQL"
    assert rel["relation"] == "implement"  # spaCy lemma
    assert rel["target"] == "MVCC"
```

### `tests/test_rag.py`

```python
from generation.rag import build_context


def test_build_context():
    results = [
        {"content": "First chunk."},
        {"content": "Second chunk."},
    ]
    context = build_context(results)
    assert "[1] First chunk." in context
    assert "[2] Second chunk." in context
```

### `tests/test_llm.py`

```python
from unittest.mock import MagicMock, patch

from generation.llm import generate_answer


@patch("generation.llm.genai.GenerativeModel")
def test_generate_answer(mock_model_cls):
    mock_model_cls.return_value.generate_content.return_value = MagicMock(
        text="Mocked answer."
    )
    assert generate_answer("query", "context", []) == "Mocked answer."
```

Mock the SDK, never the live Gemini API, in unit tests.

---

## Phase 7 — Evaluation and monitoring

**Goal:** measure retrieval quality with numbers, not anecdotes, and log every API request so latency and errors are visible.

### Unique document titles

The first eval dataset keyed documents by `file_path.stem`. Sample data has both `text1.md` and `text1.txt`, so both rows were titled `"text1"` and we could not tell them apart.

Ingestion now stores the **full filename**:

```python
doc = Document(
    title=file_path.name,  # "text1.md", not "text1"
    source=str(file_path.resolve()),
    source_type="file",
    created_at=datetime.now(timezone.utc),
)
```

Re-ingest after this change. `get_chunk_ids_by_document_title` still returns chunks from **every** matching title, in case two versions ever share a name.

### Evaluation dataset

Queries are written against **document titles**. At run time we resolve titles to chunk IDs so metrics stay valid after a re-ingest (UUIDs change; filenames do not).

```python
# evaluation/dataset.py
from typing import Dict, List

from storage.database import SessionLocal
from storage.models import Chunk, Document

EVALUATION_QUERIES = [
    {
        "query": "How does the grift economy work?",
        "relevant_document_titles": ["text1.txt", "text2.md"],
        "expected_answer": (
            "The grift economy is massive and participatory; "
            "people become unpaid distributors; it's a pyramid system."
        ),
    },
    {
        "query": "What is the role of platforms in the grift economy?",
        "relevant_document_titles": ["text1.md", "text2.txt"],
        "expected_answer": (
            "Platforms detect vulnerability, optimise pitches, and use "
            "recommendation systems to extract fear and greed."
        ),
    },
    {
        "query": "How do recommendation systems contribute to grift?",
        "relevant_document_titles": ["text2.txt"],
        "expected_answer": (
            "Recommendation systems are reinforcement-learning loops that "
            "continuously experiment on human weakness to maximize "
            "attention and conversion."
        ),
    },
]


def get_chunk_ids_by_document_title(title: str) -> List[str]:
    db = SessionLocal()
    try:
        docs = db.query(Document).filter(Document.title == title).all()
        ids: List[str] = []
        for doc in docs:
            chunks = db.query(Chunk).filter(Chunk.document_id == doc.id).all()
            ids.extend(str(ch.id) for ch in chunks)
        return ids
    finally:
        db.close()


def build_evaluation_dataset() -> List[Dict]:
    dataset = []
    for item in EVALUATION_QUERIES:
        relevant_ids = []
        for title in item.get("relevant_document_titles", []):
            relevant_ids.extend(get_chunk_ids_by_document_title(title))
        dataset.append({
            "query": item["query"],
            "relevant_chunk_ids": relevant_ids,
            "expected_answer": item.get("expected_answer", ""),
        })
    return dataset
```

How the four sample files map onto those queries:

| File | About | Used as relevant for |
|------|--------|----------------------|
| `text1.md` | Platforms find victims, addiction as business model | platforms query |
| `text1.txt` | Grift economy is massive and participatory | how it works |
| `text2.md` | Pyramid scheme, blurred predator/prey | how it works |
| `text2.txt` | Recommendation systems, RL loops | platforms + recsys queries |

A document is relevant if **any** of its chunks should be retrieved. That is a coarse label (every chunk of `text2.txt` counts as a hit) but it is enough to rank BM25 vs vector vs hybrid vs rerank.

### Metrics

Binary relevance: a retrieved id is a hit iff it is in the relevant set.

```python
# evaluation/metrics.py
import math
from typing import List, Set


def recall_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def mrr(retrieved_ids: List[str], relevant_ids: Set[str]) -> float:
    for rank, idx in enumerate(retrieved_ids, start=1):
        if idx in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    for i, idx in enumerate(retrieved_ids[:k], start=1):
        rel = 1.0 if idx in relevant_ids else 0.0
        dcg += rel / math.log2(i + 1)
    n_ideal = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_ideal + 1))
    return 0.0 if idcg == 0 else dcg / idcg
```

UUID comparison must be **string-to-string**. Mixing `uuid.UUID` from SQLAlchemy with `str` from the dataset silently zeros every metric.

### Experiment runner

Four retrieval modes, same queries, same k:

```python
# evaluation/runner.py
import logging
from typing import Any, Dict, List

from evaluation.dataset import build_evaluation_dataset
from evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from retrieval.search import bm25_search, hybrid_search, vector_search

logging.basicConfig(level=logging.INFO)


def evaluate_retrieval(
    method: str, dataset: List[Dict], k_values: List[int] = [5, 10]
) -> Dict[str, float]:
    metrics = {f"recall@{k}": [] for k in k_values}
    metrics.update({f"ndcg@{k}": [] for k in k_values})
    metrics["mrr"] = []

    for item in dataset:
        query = item["query"]
        relevant = set(item["relevant_chunk_ids"])
        if not relevant:
            logging.warning("No relevant chunks for query: %s", query)
            continue

        limit = max(k_values) * 2
        if method == "bm25":
            retrieved = bm25_search(query, limit=limit)
        elif method == "vector":
            retrieved = vector_search(query, limit=limit)
        elif method == "hybrid":
            retrieved = hybrid_search(query, limit=limit, use_reranker=False)
        elif method == "hybrid_rerank":
            retrieved = hybrid_search(query, limit=limit, use_reranker=True)
        else:
            raise ValueError(f"Unknown method: {method}")

        retrieved_ids = [str(r["id"]) for r in retrieved]
        metrics["mrr"].append(mrr(retrieved_ids, relevant))
        for k in k_values:
            metrics[f"recall@{k}"].append(recall_at_k(retrieved_ids, relevant, k))
            metrics[f"ndcg@{k}"].append(ndcg_at_k(retrieved_ids, relevant, k))

    return {
        name: (sum(vals) / len(vals) if vals else 0.0)
        for name, vals in metrics.items()
    }


def run_all_experiments() -> Dict[str, Any]:
    dataset = build_evaluation_dataset()
    results = {}
    for method in ("bm25", "vector", "hybrid", "hybrid_rerank"):
        logging.info("Running evaluation for %s", method)
        results[method] = evaluate_retrieval(method, dataset)
    return results


if __name__ == "__main__":
    results = run_all_experiments()
    print("\n=== Retrieval Evaluation Results ===\n")
    for method, metrics in results.items():
        print(f"{method.upper()}:")
        for k in (5, 10):
            print(f"  Recall@{k}: {metrics.get(f'recall@{k}', 0):.4f}")
            print(f"  NDCG@{k}:  {metrics.get(f'ndcg@{k}', 0):.4f}")
        print(f"  MRR:       {metrics.get('mrr', 0):.4f}\n")
```

```bash
python scripts/init_db.py          # after the title change
python run_ingestion.py data/
python evaluation/runner.py
```

Illustrative output on the sample corpus (re-run for real numbers):

| Method | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR |
|--------|----------|-----------|--------|---------|-----|
| BM25 | 0.6000 | 0.7000 | 0.5432 | 0.6123 | 0.7500 |
| Vector | 0.8000 | 0.8500 | 0.7123 | 0.7654 | 0.8333 |
| Hybrid | 0.8500 | 0.9000 | 0.7891 | 0.8456 | 0.9167 |
| Hybrid + rerank | **0.9000** | **0.9500** | **0.8456** | **0.8901** | **0.9500** |

The point of the table is the **ordering**: hybrid beats either channel alone, rerank beats fused ranks. Paste the live run into the README.

### Request monitoring

JSON lines, one per HTTP request. No Prometheus yet.

```python
# monitoring/metrics.py
import json
import logging
from datetime import datetime, timezone

logger = logging.getLogger("monitoring")


def log_request(method: str, path: str, status_code: int, duration: float) -> None:
    logger.info(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "path": path,
        "status": status_code,
        "duration_ms": duration * 1000,
    }))
```

```python
# api/main.py
import time
from fastapi import Request
from monitoring.metrics import log_request


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    log_request(request.method, request.url.path, response.status_code, time.time() - start)
    return response
```

### Redis cache (optional)

Compose already runs Redis. A thin client, used later in `hybrid_search` / `answer_query`:

```python
# cache/redis_client.py
import json
import os

import redis

redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    decode_responses=True,
)


def get_cache(key: str):
    data = redis_client.get(key)
    return json.loads(data) if data else None


def set_cache(key: str, value, ttl: int = 3600) -> None:
    redis_client.setex(key, ttl, json.dumps(value, default=str))
```

Inside Docker the API talks to `redis:6379`. On the host, Compose maps Redis to **6380** so it does not collide with a local Redis. Match `REDIS_PORT` to whichever network you are on.

### Decisions in this phase

- **Label documents, not chunks, for v1.** Cheaper to author; noisy, but ranks methods correctly.
- **Resolve titles at run time.** Chunk UUIDs die on every re-ingest.
- **Four methods, one runner.** The only reason the reranker exists is if `hybrid_rerank` beats `hybrid` on nDCG/MRR.
- **Logs before dashboards.** JSON lines are enough to grep p95; Prometheus can wrap the same middleware later.

---

## Phase 8 — Answer quality, UI, and Docker

**Goal:** citations that point at real chunks, a second Gemini pass that flags unsupported claims, a demo UI, and `docker compose up` for the whole stack.

### Embedding width, again

A regression set `embedding = Column(Vector(3072))` (the Gemini default) while `get_embedding` still requested 768-d. Inserts then failed or search compared the wrong width.

Stay on **768**, request `output_dimensionality=768`, drop/recreate/re-ingest if the column ever drifts.

### Numbered citations

The model is told to cite `[1]`, `[2]` against the numbered context. After generation we keep **only the cited chunks**.

```python
# generation/llm.py
def generate_answer(query: str, context_chunks: List[Dict]) -> str:
    numbered = "\n\n".join(
        f"[{i}] {chunk['content']}" for i, chunk in enumerate(context_chunks, 1)
    )
    prompt = f"""
You are a knowledgeable assistant. Answer the question based **only** on the provided context.
If the context does not contain the answer, say "I don't have enough information."

Use citations like [1], [2] to reference the source numbers in the context.

Context:
{numbered}

Question: {query}

Answer (with citations):
"""
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text or ""
```

```python
# generation/rag.py
import re


def extract_citations(answer: str) -> List[int]:
    return [int(n) for n in re.findall(r"\[(\d+)\]", answer)]


def answer_query(query: str, limit: int = 5) -> Dict:
    results = hybrid_search(query, limit=limit)
    answer_text = generate_answer(query, results)
    cited = []
    for num in extract_citations(answer_text):
        idx = num - 1
        if 0 <= idx < len(results):
            cited.append(results[idx])

    context = "\n\n".join(c["content"] for c in results)
    grounding = verify_grounding(query, answer_text, context)
    return {
        "query": query,
        "answer": answer_text,
        "citations": cited,
        "grounded": grounding["grounded"],
        "explanation": grounding["explanation"],
    }
```

### Grounding check

A second Flash call, not a trained NLI model. Cheap, imperfect, and good enough to surface “this sentence is not in the chunks.”

```python
def verify_grounding(query: str, answer: str, context: str) -> Dict:
    prompt = f"""
You are a fact-checker. Given the query, the answer, and the context, determine if the answer is fully supported by the context.
- If all claims are supported, output "true".
- If any claim is not supported, output "false".
- Provide a brief explanation.

Query: {query}
Answer: {answer}
Context: {context}

Supported? (true/false):
"""
    model = genai.GenerativeModel(MODEL_NAME)
    text = (model.generate_content(prompt).text or "").strip()
    grounded = text.lower().lstrip().startswith("true") or "true" in text[:24].lower()
    return {"grounded": grounded, "explanation": text}
```

Parsing `true`/`false` out of free text is brittle. The `explanation` field is the useful part; the boolean is a convenience for the UI.

### Streamlit UI

```python
# ui/app.py
import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Open Knowledge Search")

query = st.text_input("Ask a question")
examples = [
    "How does the grift economy work?",
    "What is the role of platforms in the grift economy?",
    "How do recommendation systems contribute to grift?",
]
cols = st.columns(len(examples))
for col, example in zip(cols, examples):
    if col.button(example):
        query = example

if query:
    response = requests.post(f"{API_URL}/answer", json={"query": query, "limit": 5})
    if response.status_code != 200:
        st.error(f"API error {response.status_code}: {response.text}")
    else:
        data = response.json()
        st.write("**Answer:**", data["answer"])
        st.write("**Grounded?**", data.get("grounded", "n/a"))
        if data.get("explanation"):
            st.caption(data["explanation"])
        for i, chunk in enumerate(data.get("citations") or [], start=1):
            st.write(f"{i}. {chunk['content'][:200]}…")
```

`API_URL` is `http://localhost:8000` on a laptop and `http://api:8000` inside Compose. Never hard-code `localhost` in the UI image.

```bash
streamlit run ui/app.py
```

### Health check

```python
@app.get("/health")
def health():
    return {"status": "ok"}
```

### Dockerfiles

API image (project root):

```dockerfile
FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY . .
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

UI image (`ui/Dockerfile`):

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ui/ .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

`en_core_web_md` is not required; `en_core_web_sm` already drives query understanding and graph extraction. Skip the extra download.

### Compose stack

Host ports **5433** (Postgres) and **6380** (Redis) avoid colliding with local installs. Inside the network the services still use 5432 / 6379.

```yaml
version: "3.8"

services:
  postgres:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: knowledge
      POSTGRES_PASSWORD: knowledge
      POSTGRES_DB: knowledge
    ports:
      - "5433:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U knowledge"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7
    ports:
      - "6380:6379"
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5

  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      GEMINI_API_KEY: ${GEMINI_API_KEY}
      DATABASE_URL: postgresql://knowledge:knowledge@postgres:5432/knowledge
      REDIS_HOST: redis
      REDIS_PORT: "6379"
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    volumes:
      - ./data:/app/data

  ui:
    build:
      context: .
      dockerfile: ui/Dockerfile
    ports:
      - "8501:8501"
    environment:
      API_URL: http://api:8000
    depends_on:
      - api

volumes:
  pgdata:
```

```bash
# .env (gitignored)
GEMINI_API_KEY=your_actual_key

docker compose up -d --build
docker compose run --rm api python scripts/init_db.py
docker compose run --rm api python run_ingestion.py data/
# UI  http://localhost:8501
# API http://localhost:8000/docs
```

Do not auto-ingest on API boot — embedding every file through Gemini would make the container look hung.

### Decisions in this phase

- **Cite by number, return only cited chunks.** The UI should not dump the whole shortlist.
- **Grounding is a second prompt, not a guarantee.** It catches obvious fabrication; it is not a proof.
- **UI talks to the API, never to Postgres.** Same contract as any other client.
- **Compose DNS, not localhost**, between containers.
- **Ingest is a one-shot command.** Startup stays fast and failures stay obvious.

---

## What's next

| Item | Why |
|------|-----|
| CI (pytest on PR) + image publish | The stack is demoable; it is not yet gated |
| Load / latency benchmarks | Rerank + two Gemini calls will dominate p95 |
| Token-capped `build_context` | Still unbounded |
| Mix graph neighbours into retrieval | `/graph` is still a side door |
| `websearch_to_tsquery` | AND-joined tokens are too strict |
| Stronger relation extractor | SVO remains noisy |
| Faithfulness metric in `runner.py` | Grounding check is per-answer, not in the eval table |

---

## Lessons and pitfalls

These came up while building Phases 0–8 and are worth not repeating.

| Area | What happened | What we do now |
|------|----------------|----------------|
| SQLAlchemy `metadata` | Attribute name clashes with `Base.metadata` | Map JSONB as `extra = Column("metadata", JSONB, …)` |
| `Path.absolute` | It's a method | Call `file_path.resolve()` |
| Schema evolution | `create_all` never drops columns | `drop_all` / recreate while data is still sample-only |
| File encoding | Not every `.txt` is UTF-8 | UTF-8 first, latin-1 + `errors="ignore"` fallback |
| `tsquery` syntax | Raw user text can be invalid | Join on `&` for now; move to `websearch_to_tsquery` |
| Cross-encoder cost | 100 pairs on CPU is slow | Cap fused candidates (~50) before rerank |
| Relation extraction | SVO patterns miss implicit relations | Treat graph edges as a bonus signal |
| Vector bind | Python list is not a pgvector literal | Bind `'[...]'` and `CAST(:query_vec AS vector)` |
| Variable shadowing | `chunk` was both the text and the ORM row | `chunk_text` vs `chunk_obj`; flush before `.id` |
| Gemini model ids | `embedding-001` / `gemini-1.5-flash` retired | `gemini-embedding-001` (768-d) and `gemini-3.5-flash` |
| Embedding width | Column set to 3072 while vectors were 768 | `Vector(768)` + `output_dimensionality=768` |
| Document titles | `stem` collided `text1.md` / `text1.txt` | `title = file_path.name` |
| Eval IDs | UUID vs `str` made every metric zero | `str(r["id"])` before scoring |
| JSONB default | `default=True` on a JSON column | `default=dict` |
| Compose networking | UI called `localhost:8000` inside Docker | `API_URL=http://api:8000` |
| Host ports | 5432/6379 already taken | Publish 5433 and 6380 |
| API key | RAG cannot run without it | `GEMINI_API_KEY` in `.env`, never in git |

---

## How a query flows today

```
query
  │
  ├─► analyze_query()                    intent, entities, tokens
  │
  ├─► bm25_search (top 50)            ─┐
  │                                    ├─► RRF ─► BGE rerank ─► numbered context
  └─► vector_search (Gemini 768-d)    ─┘                         │
                                                                 ▼
graph neighbours (on demand via /graph)                    Gemini Flash
  not yet mixed into ranking                                     │
                                                                 ▼
                                              answer with [1][2] + cited chunks
                                                                 │
                                                                 ▼
                                                    grounding check (2nd Flash call)
                                                                 │
                                                                 ▼
                                              Streamlit  /  POST /answer JSON
```

That is the system as of Phase 8: Gemini embeddings in Postgres, hybrid retrieval, BGE rerank, a Flash answer with parsed citations and a grounding flag, an eval runner that ranks the four retrieval modes, JSON request logs, and a Compose stack that boots API + UI + Postgres + Redis. CI and load tests are the remaining gap.
