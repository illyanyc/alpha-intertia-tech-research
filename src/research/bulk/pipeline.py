"""The bulk-ingest job: core set -> hop expansion with pruning -> legitimate fetch -> chunk -> embed -> store.

Resumable: every phase reads its inputs from the job store, so re-running a job skips finished work. Each
window of papers is fetched concurrently, embedded in batches, written to Turbopuffer (one ``Store.upsert``
per paper, which also updates the document registry), and snapshotted as Parquet in the raw store. Spend is
charged per window against the job's ingest cap; the job stops as "capped" before it would pass it.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from research.bulk.fetch import FETCH_REVISION, Fetched, LegitFetcher
from research.bulk.jobs import JobStore
from research.bulk.openalex import OpenAlexBudget, OpenAlexClient, PruneRule, keep
from research.bulk.rawstore import RawStore
from research.bulk.registry import DocRegistry
from research.bulk.snapshot import read_metas, write_ids
from research.bulk.sources import DEFAULT_INTERVALS
from research.embedder import DocumentEmbedder
from research.models import AddItemsRequest, ItemRow
from research.seed_ingest import chunk_words, pdf_pages
from research.store import Store

log = logging.getLogger("research.bulk")
CONFIG = Path(__file__).resolve().parents[3] / "config" / "ingest.toml"
WANTED_NOTE = f"no legitimate full text (fetch rev {FETCH_REVISION})"


class IngestRates(BaseModel):
    modal_gpu_usd_per_second: float = 0.000206
    modal_cpu_usd_per_second: float = 0.0000613
    turbopuffer_usd_per_gb: float = 2.0
    openalex_usd_per_request: float = 0.0001


class IngestCaps(BaseModel):
    job_usd_default: float = 50.0
    day_usd: float = 60.0
    # "day": a job's cap_usd is its budget per ET day (it waits for midnight ET, then continues);
    # "total": over the job's whole life (it stops as capped). A job's own cap_period overrides this.
    job_period: Literal["total", "day"] = "total"


class PilotSpec(BaseModel):
    topics: list[str]
    phrases: list[str]
    year_min: int = 2010
    cited_min: int = 5
    max_core: int = 7000
    hops: int = 1
    # "api" fetches hop metadata from the OpenAlex API; "snapshot" waits for an import from the public snapshot.
    metadata_source: Literal["api", "snapshot"] = "api"
    # Hops whose pruned papers are still indexed (metadata + abstract row, no full-text fetch) so they can be
    # upgraded later; their kept papers get the full-text path.
    abstract_tier_hops: list[int] = Field(default_factory=list)
    min_parents_by_hop: dict[str, int] = Field(default_factory=lambda: {"1": 2, "2": 3})


class Batching(BaseModel):
    window_papers: int = 48
    fetch_concurrency: int = 12
    embed_batch: int = 64
    max_chunks_per_doc: int = 120
    embed_concurrency: int = 4    # parallel embedder requests (one GPU container each)
    abstract_window: int = 512    # papers per window on the abstract-only tier (no fetch)
    write_concurrency: int = 8    # parallel per-paper Turbopuffer upserts within a window


class FetchSources(BaseModel):
    follow_landings: bool = True
    sources: list[Literal["unpaywall", "osti"]] = Field(default_factory=lambda: ["unpaywall", "osti"])
    crossref_dois: bool = True  # look up a DOI by exact title for papers without one, before Unpaywall
    intervals_s: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_INTERVALS))


class IngestConfig(BaseModel):
    caps: IngestCaps = Field(default_factory=IngestCaps)
    rates: IngestRates = Field(default_factory=IngestRates)
    pilot: PilotSpec
    # Core-set specs for other corpora (``[specs.<corpus>]``); a corpus without one uses ``pilot``.
    specs: dict[str, PilotSpec] = Field(default_factory=dict)
    batching: Batching = Field(default_factory=Batching)
    fetch: FetchSources = Field(default_factory=FetchSources)

    @classmethod
    def load(cls, path: Path = CONFIG) -> IngestConfig:
        return cls.model_validate(tomllib.loads(path.read_text()))

    def spec_for(self, corpus: str) -> PilotSpec:
        return self.specs.get(corpus, self.pilot)


def core_filter(spec: PilotSpec) -> str:
    phrases = " OR ".join(f'"{p}"' for p in spec.phrases)
    return (f"topics.id:{'|'.join(spec.topics)},title_and_abstract.search:{phrases},"
            f"publication_year:>{spec.year_min - 1},cited_by_count:>{spec.cited_min - 1}")


class JobCapped(RuntimeError):
    pass


class JobDayCapped(JobCapped):
    """Today's (ET) budget is spent; the job continues after midnight ET."""


class JobPaused(RuntimeError):
    pass


class JobWaiting(RuntimeError):
    """The next hop needs a snapshot import; the needed ids have been written for the extractor."""


@dataclass
class BulkIngest:
    jobs: JobStore
    store: Store
    registry: DocRegistry
    raw: RawStore
    embedder: DocumentEmbedder
    openalex: OpenAlexClient
    fetcher: LegitFetcher
    config: IngestConfig
    gpu: bool = True
    snapshot_dir: Path | None = None
    _oa_charged: int = 0
    _oa_usd_charged: float = 0.0
    window_seq: int = 0
    day_poll_s: float = 60.0
    stats: Counter = field(default_factory=Counter)

    # ------------------------------------------------------------------ spend

    def _charge_openalex(self, job_id: str) -> None:
        """Charge what OpenAlex reported per request; fall back to the configured rate when it reports nothing."""
        new_requests = self.openalex.requests - self._oa_charged
        new_usd = self.openalex.spent_usd - self._oa_usd_charged
        if new_requests:
            usd = new_usd if new_usd > 0 else new_requests * self.config.rates.openalex_usd_per_request
            self.jobs.add_spend(job_id, openalex=usd)
            self._oa_charged = self.openalex.requests
            self._oa_usd_charged = self.openalex.spent_usd

    def _check(self, job_id: str, next_cost: float = 0.0) -> None:
        status = self.jobs.status(job_id)
        if status == "paused":
            raise JobPaused(job_id)
        s = self.jobs.summary(job_id)
        if s is None:
            return
        sp = s.spend
        if sp.cap_period == "day":
            if sp.today_usd + next_cost > sp.cap_usd:
                raise JobDayCapped(f"daily cap reached: ${sp.today_usd:.2f} of ${sp.cap_usd:.2f} on {sp.day} (ET); "
                                   "continues after midnight ET")
        elif sp.total_usd + next_cost > sp.cap_usd:
            raise JobCapped(f"spent ${sp.total_usd:.2f} of ${sp.cap_usd:.2f}")

    async def _wait_for_next_day(self, job_id: str) -> None:
        """Hold a day-capped job until the ET day changes; a pause from the dashboard ends the wait."""
        day = self.jobs.today()
        while self.jobs.today() == day and self.jobs.status(job_id) == "running":  # noqa: ASYNC110 - state lives in SQLite
            await asyncio.sleep(self.day_poll_s)

    async def _gather_writes(self, items: list[Any], write: Any) -> None:
        """Run ``write(item)`` for each item, ``write_concurrency`` at a time (one upsert is two round trips)."""
        sem = asyncio.Semaphore(max(1, self.config.batching.write_concurrency))

        async def one(item: Any) -> None:
            async with sem:
                await write(item)

        await asyncio.gather(*(one(i) for i in items))

    # ------------------------------------------------------------------ phases

    async def select_core(self, job_id: str, spec: PilotSpec) -> int:
        if self.jobs.papers(job_id, hop=0, limit=1):
            return 0
        self.jobs.set(job_id, phase="core")
        metas = await self.openalex.search(core_filter(spec), max_results=spec.max_core)
        self._charge_openalex(job_id)
        n = self.jobs.add_papers(job_id, 0, [(m["openalex_id"], m, 0) for m in metas])
        for p in self.jobs.papers(job_id, hop=0, states=("discovered",), limit=10**7):
            self.jobs.mark(job_id, p["openalex_id"], "kept")
        return n

    async def expand(self, job_id: str, hop: int, rule: PruneRule) -> tuple[int, int]:
        """Add hop ``hop`` from the references of every kept paper at ``hop - 1``; prune; return (kept, pruned)."""
        self.jobs.set(job_id, phase=f"hop{hop}")
        parents = self.jobs.papers(job_id, hop=hop - 1, states=("kept", "stored", "wanted"), limit=10**7)
        known = self.jobs.known_ids(job_id)
        counts: Counter = Counter()
        for p in parents:
            counts.update(set(p["meta"].get("refs") or []))
        todo = [oid for oid in counts if oid not in known]
        spec = self._spec(job_id)
        rule = rule.model_copy(update={"min_parents": spec.min_parents_by_hop.get(str(hop), rule.min_parents)})
        kept = pruned = 0
        if spec.metadata_source == "snapshot":
            snap = self.snapshot_path(job_id, hop)
            if not snap.exists():
                ids_path = snap.with_name(f"hop{hop}-ids.txt.gz")
                write_ids(ids_path, sorted(todo))
                raise JobWaiting(f"waiting for the snapshot import of hop {hop}: {len(todo)} ids in {ids_path}")
            batch: list[dict[str, Any]] = []
            for m in read_metas(snap):
                if m["openalex_id"] in known or m["openalex_id"] not in counts:
                    continue
                batch.append(m)
                if len(batch) >= 5000:
                    k, p_ = self._admit(job_id, hop, batch, counts, rule)
                    kept, pruned, batch = kept + k, pruned + p_, []
            k, p_ = self._admit(job_id, hop, batch, counts, rule)
            return kept + k, pruned + p_
        for i in range(0, len(todo), 500):
            self._check(job_id)
            metas = await self.openalex.works(todo[i:i + 500])
            self._charge_openalex(job_id)
            k, p_ = self._admit(job_id, hop, metas, counts, rule)
            kept, pruned = kept + k, pruned + p_
        return kept, pruned

    def _admit(self, job_id: str, hop: int, metas: list[dict[str, Any]], counts: Counter, rule: PruneRule
               ) -> tuple[int, int]:
        if not metas:
            return 0, 0
        self.jobs.add_papers(job_id, hop, [(m["openalex_id"], m, counts[m["openalex_id"]]) for m in metas])
        kept = pruned = 0
        for m in metas:
            ok, reason = keep(m, counts[m["openalex_id"]], rule)
            self.jobs.mark(job_id, m["openalex_id"], "kept" if ok else "pruned", error=None if ok else reason)
            kept += ok
            pruned += not ok
        return kept, pruned

    def snapshot_path(self, job_id: str, hop: int) -> Path:
        root = self.snapshot_dir or Path("state/snapshots")
        return root / job_id / f"hop{hop}.jsonl.gz"

    def _spec(self, job_id: str) -> PilotSpec:
        s = self.jobs.summary(job_id)
        return PilotSpec.model_validate((s.params if s else {}).get("spec") or self.config.pilot.model_dump())

    async def ingest_kept(self, job_id: str, corpus: str) -> None:
        self.jobs.set(job_id, phase="fetch")
        win = self.config.batching.window_papers
        while True:
            self._check(job_id)
            batch = self.jobs.stale_wanted(job_id, WANTED_NOTE, limit=win)
            if not batch:
                break
            await self._window(job_id, corpus, batch)
        while True:
            self._check(job_id)
            batch = self.jobs.papers(job_id, states=("kept",), limit=win)
            if not batch:
                break
            await self._window(job_id, corpus, batch)
        for hop in self._spec(job_id).abstract_tier_hops:
            self.jobs.set(job_id, phase="embed")
            while True:
                self._check(job_id)
                batch = self.jobs.papers(job_id, hop=hop, states=("pruned",),
                                         limit=self.config.batching.abstract_window)
                if not batch:
                    break
                await self._abstract_window(job_id, corpus, batch)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        """Split across ``embed_concurrency`` parallel requests (one GPU container each)."""
        if not texts:
            return []
        n = max(1, min(self.config.batching.embed_concurrency, len(texts) // self.config.batching.embed_batch or 1))
        size = -(-len(texts) // n)
        parts = await asyncio.gather(*(self.embedder.embed_documents(texts[i:i + size])
                                       for i in range(0, len(texts), size)))
        return [v for part in parts for v in part]

    async def _abstract_window(self, job_id: str, corpus: str, papers: list[dict[str, Any]]) -> None:
        """Abstract-only tier: one embedded title+abstract row per paper, no fetch; upgradeable later."""
        texts = [f"{p['meta']['title']}\n\n{p['meta'].get('abstract') or ''}".strip() for p in papers]
        rate = self.config.rates.modal_gpu_usd_per_second if self.gpu else self.config.rates.modal_cpu_usd_per_second
        self._check(job_id, len(texts) / (50.0 if self.gpu else 1.2) * rate)
        t0 = time.monotonic()
        vectors = await self._embed(texts)
        self.jobs.add_spend(job_id, modal=(time.monotonic() - t0) * rate)
        written = 0
        rows_out: list[dict[str, Any]] = []
        items = []
        for p, text, vec in zip(papers, texts, vectors, strict=True):
            m = p["meta"]
            doc_id = f"openalex:{p['openalex_id']}"
            row = ItemRow(id=f"{doc_id}#a", modality="abstract", vector=vec, text=text, title=m["title"][:1000],
                          year=m.get("year"), doi=m.get("doi"), url=m.get("landing_url"),
                          authors=m.get("authors") or [],
                          cited_by=m.get("cited_by"), kind="bulk", license=m.get("license") or "unknown",
                          extract_version="bulk-v1", shelf=m.get("field") or "unknown")
            items.append((p, text, vec, m, doc_id, row))

        async def write(item: tuple[Any, ...]) -> None:
            _, _, _, _, doc_id, row = item
            await self.store.upsert(AddItemsRequest(corpus=corpus, source_key=doc_id, rows=[row]))

        await self._gather_writes(items, write)
        for p, text, vec, m, doc_id, row in items:
            self.registry.upsert(corpus, doc_id, hop=p["hop"], status="indexed", oa_status=m.get("oa_status"),
                                 openalex_id=p["openalex_id"], venue=m.get("venue"), cited_by=m.get("cited_by"),
                                 cited_by_kept=p.get("parent_count") or 0, abstract=m.get("abstract") or None)
            self.jobs.mark(job_id, p["openalex_id"], "abstract", rows=1)
            written += len(text.encode()) + 768 * 4 + 200
            rows_out.append({"id": row.id, "key": doc_id, "modality": "abstract", "vector": vec, "text": text,
                             "title": row.title, "doi": row.doi, "year": row.year, "hop": p["hop"],
                             "license": row.license, "file": None, "page": None})
        self.jobs.add_spend(job_id, turbopuffer=written / 1e9 * self.config.rates.turbopuffer_usd_per_gb)
        self.window_seq += 1
        await self._snapshot(job_id, corpus, rows_out)

    async def _window(self, job_id: str, corpus: str, papers: list[dict[str, Any]]) -> None:
        sem = asyncio.Semaphore(self.config.batching.fetch_concurrency)

        async def fetch(p: dict[str, Any]) -> Fetched | None:
            async with sem:
                return await self.fetcher.fetch(p["meta"])

        work: list[tuple[dict[str, Any], Fetched | None]] = []
        for p in papers:
            dup = self.registry.find_by_doi(corpus, p["meta"].get("doi"))
            if dup and dup != f"openalex:{p['openalex_id']}":
                self.jobs.mark(job_id, p["openalex_id"], "duplicate", error=f"already indexed as {dup}")
                continue
            work.append((p, None))
        fetched = await asyncio.gather(*(fetch(p) for p, _ in work))
        work = [(p, f) for (p, _), f in zip(work, fetched, strict=True)]

        docs: list[tuple[dict[str, Any], Fetched | None, Any, list[tuple[int | None, str]]]] = []
        for p, f in work:
            m = p["meta"]
            chunks: list[tuple[int | None, str]] = []
            raw = None
            if f is not None:
                try:
                    pages = await asyncio.to_thread(pdf_pages, f.data)
                    chunks = [(pg.page, c) for pg in pages for c in chunk_words(pg.text)]
                    chunks = chunks[: self.config.batching.max_chunks_per_doc]
                except Exception as exc:  # noqa: BLE001 - a broken PDF must not stop the window
                    self.jobs.mark(job_id, p["openalex_id"], "kept", error=f"pdf unreadable: {exc}"[:300])
                    chunks = []
                if chunks:
                    raw = await self.raw.put(f.data, f.content_type)
            docs.append((p, f if chunks else None, raw, chunks))

        texts: list[str] = []
        for p, _, _, chunks in docs:
            m = p["meta"]
            texts.append(f"{m['title']}\n\n{m.get('abstract') or ''}".strip())
            texts.extend(c for _, c in chunks)
        rate = self.config.rates.modal_gpu_usd_per_second if self.gpu else self.config.rates.modal_cpu_usd_per_second
        est_seconds = len(texts) / (250.0 if self.gpu else 1.2)
        self._check(job_id, est_seconds * rate)
        t0 = time.monotonic()
        vectors = await self._embed(texts)
        seconds = time.monotonic() - t0
        self.jobs.add_spend(job_id, modal=seconds * rate)
        self.stats["embed_seconds"] += seconds
        self.stats["texts"] += len(texts)

        vec = iter(vectors)
        parquet_rows: list[dict[str, Any]] = []
        written_bytes = 0
        prepared: list[tuple[Any, ...]] = []
        for p, f, raw, chunks in docs:
            m = p["meta"]
            doc_id = f"openalex:{p['openalex_id']}"
            if f is not None:
                if f.doi and not m.get("doi"):
                    m["doi"] = f.doi
                m["fulltext"] = {"source": f.source, "url": f.url, "license": f.license,
                                 "fetch_revision": FETCH_REVISION}
                self.jobs.update_meta(job_id, p["openalex_id"], m)
            license_ = (f.license if f else None) or m.get("license") or "unknown"
            common = dict(title=m["title"][:1000], year=m.get("year"), doi=m.get("doi"), url=m.get("landing_url"),
                          authors=m.get("authors") or [], cited_by=m.get("cited_by"), kind="bulk",
                          license=license_, file=raw.key if raw else None, extract_version="bulk-v1",
                          shelf=m.get("field") or "unknown")
            rows = [ItemRow(id=f"{doc_id}#a", modality="abstract", vector=next(vec),
                            text=f"{m['title']}\n\n{m.get('abstract') or ''}".strip(), **common)]
            rows += [ItemRow(id=f"{doc_id}#{n}", modality="chunk", vector=next(vec), text=t, page=pg, **common)
                     for n, (pg, t) in enumerate(chunks)]
            prepared.append((p, f, raw, chunks, m, doc_id, rows))

        async def write(item: tuple[Any, ...]) -> None:
            doc_id, rows = item[5], item[6]
            await self.store.upsert(AddItemsRequest(corpus=corpus, source_key=doc_id, rows=rows))

        await self._gather_writes(prepared, write)
        for p, f, raw, chunks, m, doc_id, rows in prepared:
            status = "indexed" if chunks else "wanted"
            self.registry.upsert(
                corpus, doc_id, hop=p["hop"], status=status, oa_status=m.get("oa_status"), openalex_id=p["openalex_id"],
                venue=m.get("venue"), cited_by=m.get("cited_by"), cited_by_kept=p.get("parent_count") or 0,
                source_url=f.url if f else None, fulltext_source=f.source if f else None,
                abstract=m.get("abstract") or None,
                **({"raw_key": raw.key, "raw_sha256": raw.sha256, "raw_size": raw.size,
                    "raw_content_type": raw.content_type} if raw else {}),
            )
            self.jobs.mark(job_id, p["openalex_id"], "stored" if chunks else "wanted", rows=len(rows),
                           fetched=1 if chunks else 0, error=None if chunks else WANTED_NOTE)
            for r in rows:
                d = r.model_dump(exclude_none=True)
                written_bytes += len(r.text.encode()) + 768 * 4 + 200
                parquet_rows.append({
                    "id": d["id"], "key": doc_id, "modality": d["modality"], "vector": d["vector"], "text": d["text"],
                    "title": d.get("title"), "doi": d.get("doi"), "year": d.get("year"), "hop": p["hop"],
                    "license": d.get("license"), "file": d.get("file"), "page": d.get("page"),
                })
        self.jobs.add_spend(job_id, turbopuffer=written_bytes / 1e9 * self.config.rates.turbopuffer_usd_per_gb)
        if parquet_rows:
            self.window_seq += 1
            await self._snapshot(job_id, corpus, parquet_rows)

    async def _snapshot(self, job_id: str, corpus: str, rows: list[dict[str, Any]]) -> str:
        table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="zstd")
        ns = self.store.namespace_name(corpus)
        key = f"vectors/{ns}/{job_id}/{int(time.time() * 1000):013d}-{self.window_seq:06d}.parquet"
        await self.raw.put_at(key, buf.getvalue(), "application/vnd.apache.parquet")
        return key

    # ------------------------------------------------------------------ run

    async def run(self, job_id: str) -> str:
        s = self.jobs.summary(job_id)
        assert s is not None
        spec = PilotSpec.model_validate(s.params.get("spec") or self.config.pilot.model_dump())
        rule = PruneRule(core_topics=spec.topics)
        self.jobs.set(job_id, status="running", last_error=None)
        try:
            await self.select_core(job_id, spec)
            waiting: JobWaiting | None = None
            for hop in range(1, spec.hops + 1):
                if self.jobs.papers(job_id, hop=hop, limit=1):
                    continue
                try:
                    await self.expand(job_id, hop, rule)
                except JobWaiting as exc:
                    # the id list is written; ingest what is already kept while the snapshot is extracted
                    waiting = exc
                    break
            await self.ingest_kept(job_id, s.corpus)
            if waiting is not None:
                raise waiting
            self.jobs.set(job_id, status="done", phase="done")
        except JobPaused:
            self.jobs.set(job_id, status="paused")
        except JobDayCapped as exc:
            self.jobs.set(job_id, last_error=str(exc))
            await self._wait_for_next_day(job_id)
            if self.jobs.status(job_id) == "running":
                self.jobs.set(job_id, last_error=None)
        except JobWaiting as exc:
            self.jobs.set(job_id, status="paused", last_error=str(exc))
        except JobCapped as exc:
            self.jobs.set(job_id, status="capped", last_error=str(exc))
        except OpenAlexBudget as exc:
            self.jobs.set(job_id, status="paused", last_error=f"OpenAlex daily budget reached ({exc}); resume later "
                          "or set OPENALEX_API_KEY")
        except Exception as exc:
            self.jobs.set(job_id, status="failed", last_error=f"{type(exc).__name__}: {exc}"[:1000])
            raise
        finally:
            self._charge_openalex(job_id)
        return self.jobs.status(job_id) or "unknown"


PARQUET_SCHEMA = pa.schema([
    ("id", pa.string()), ("key", pa.string()), ("modality", pa.string()), ("vector", pa.list_(pa.float32(), 768)),
    ("text", pa.string()), ("title", pa.string()), ("doi", pa.string()), ("year", pa.int32()), ("hop", pa.int32()),
    ("license", pa.string()), ("file", pa.string()), ("page", pa.int32()),
])
