# Development Process

This page is a development log for **Open Knowledge Search**: why each piece exists, what was built in each phase, and the decisions that shaped the codebase.

The work so far covers **Phases 0–5** — from an empty repo to hybrid retrieval, neural reranking, query understanding, and a first knowledge graph. Phases 6–8 (RAG, evaluation, production hardening) are outlined at the end.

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
| **6** | RAG pipeline — context builder, LLM answers, citations | Planned |
| **7** | Answer verification, evaluation framework, monitoring | Planned |
| **8** | Production hardening — caching, failure handling, CI/CD, benchmarks | Planned |

```mermaid
flowchart LR
    A[Documents] --> B[Ingestion]
    B --> C[(PostgreSQL + pgvector)]
    B --> D[(Entities & Relations)]
    E[User query] --> F[Query understanding]
    F --> G[Hybrid search]
    C --> G
    G --> H[RRF fusion]
    H --> I[Cross-encoder rerank]
    D --> J[Graph traversal]
    F --> J
    I --> K[Results]
    J --> K
```

---

## Tech stack

Chosen for a local, portfolio-scale system that still looks like production architecture.

| Layer | Choice | Why |
|-------|--------|-----|
| Language | Python 3.11+ | Async ecosystem, ML libraries |
| API | FastAPI + Uvicorn | Simple, typed, auto OpenAPI |
| Database | PostgreSQL 16 + pgvector | One store for rows, full-text, and vectors |
| Cache | Redis 7 | Reserved for later caching |
| ORM | SQLAlchemy + psycopg2 | Models map cleanly onto Postgres types |
| Settings | Pydantic v2 / pydantic-settings | Typed config from `.env` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | 384-dim, runs locally, ~90 MB |
| Reranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` | Better ranking than bi-encoders |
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

## What's next

| Phase | What it adds |
|-------|----------------|
| **6 — RAG** | Context builder from reranked chunks + graph facts → LLM answer with citations |
| **7 — Evaluation** | Answer verification, a labelled set, metrics (nDCG, recall@k, faithfulness), monitoring |
| **8 — Hardening** | Redis caching, timeouts/retries, CI/CD, ingestion/search benchmarks |

Immediate follow-ups on the current stack:

1. Feed related entities back into BM25 / vector queries when intent is `multi-hop` or `comparison`.
2. Replace SVO heuristics with a stronger relation extractor once noise is measured.
3. Add `websearch_to_tsquery` so users can type natural queries instead of AND-joined tokens.

---

## Lessons and pitfalls

These came up while building Phases 0–5 and are worth not repeating.

| Area | What happened | What we do now |
|------|----------------|----------------|
| SQLAlchemy `metadata` | Attribute name clashes with `Base.metadata` | Map JSONB as `extra = Column("metadata", JSONB, …)` |
| `Path.absolute` | It's a method | Call `file_path.resolve()` |
| Schema evolution | `create_all` never drops columns | `drop_all` / recreate while data is still sample-only; Alembic later |
| File encoding | Not every `.txt` is UTF-8 | UTF-8 first, latin-1 + `errors="ignore"` fallback |
| Model downloads | MiniLM ~90 MB, cross-encoder ~400 MB, first run needs network | Load once, lazy-load the reranker |
| `tsquery` syntax | Raw user text can be invalid | Join on `&` for now; move to `websearch_to_tsquery` |
| Cross-encoder cost | 100 pairs on CPU is slow | Cap fused candidates (~50) before rerank |
| Relation extraction | SVO patterns miss prepositional and implicit relations | Treat graph edges as a bonus signal, not ground truth |
| Entity identity | Same concept, different surface forms | Unique `name` plus a future normalizer |

---

## How a query flows today

```
query
  │
  ├─► analyze_query()          intent, entities, tokens
  │
  ├─► bm25_search (top 50)  ─┐
  │                           ├─► RRF fusion ─► cross-encoder rerank ─► results
  └─► vector_search (top 50)─┘
                                              │
graph neighbours (on demand via /graph)  ─────┘  not yet mixed into ranking
```

That is the system as of Phase 5: ingest locally, retrieve with two complementary indexes, rerank with a cross-encoder, and grow a knowledge graph beside it.
