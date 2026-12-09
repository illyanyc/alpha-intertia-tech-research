"""OpenAlex snapshot extraction: metadata, abstracts and citation edges for a set of work ids, from the free
public Parquet snapshot (``s3://openalex/data/parquet/works/``, ~744 GB, ~1,900 files), instead of the API.

Runs on a temporary droplet with no secrets: it reads the public bucket anonymously and writes JSONL (one
paper per line, the same shape as ``research.bulk.openalex.to_meta``) that is copied back to the crawl machine
and imported with ``research-bulk import-snapshot``. Depends only on the standard library and pyarrow.

    python -m research.bulk.snapshot extract --ids hop1-ids.txt.gz --out hop1.jsonl.gz --workers 8
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

BUCKET = "openalex"
PREFIX = "data/parquet/works/"
COLUMNS = [
    "id", "doi", "title", "publication_year", "cited_by_count", "referenced_works", "primary_topic", "open_access",
    "best_oa_location", "locations", "authorships", "abstract_inverted_index", "ids", "primary_location", "type",
]


def short(url: str | None) -> str | None:
    return url.rsplit("/", 1)[-1] if url else None


def abstract_text(inverted: str | dict | None) -> str:
    if not inverted:
        return ""
    idx = json.loads(inverted) if isinstance(inverted, str) else inverted
    if not isinstance(idx, dict):
        return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in idx.items() for p in ps))


def authorship(a: dict[str, Any] | None) -> dict[str, Any]:
    """Same as ``research.bulk.openalex.authorship``, copied so this file runs alone on the droplet."""
    author = (a or {}).get("author") or {}
    return {
        "author": {k: author.get(k) for k in ("id", "display_name", "orcid")},
        "institutions": [{k: i.get(k) for k in ("id", "display_name", "ror", "country_code")}
                         for i in ((a or {}).get("institutions") or [])[:5] if i],
    }


def row_to_meta(r: dict[str, Any]) -> dict[str, Any]:
    """A snapshot row in the shape of ``openalex.to_meta`` (API responses)."""
    topic = r.get("primary_topic") or {}
    best = r.get("best_oa_location") or {}
    loc = r.get("primary_location") or {}
    ids = r.get("ids") or {}
    if isinstance(ids, list):  # pyarrow returns map<string,string> as a list of (key, value) pairs
        ids = dict(ids)
    doi = (r.get("doi") or "").replace("https://doi.org/", "") or None
    locations = [
        {"pdf_url": x.get("pdf_url"), "landing_page_url": x.get("landing_page_url"), "license": x.get("license"),
         "version": x.get("version"), "host": (x.get("source") or {}).get("display_name")}
        for x in (r.get("locations") or []) if x and (x.get("pdf_url") or x.get("is_oa"))
    ]
    return {
        "openalex_id": short(r["id"]),
        "doi": doi,
        "title": r.get("title") or "",
        "year": r.get("publication_year"),
        "cited_by": r.get("cited_by_count") or 0,
        "refs": [short(x) for x in (r.get("referenced_works") or []) if x],
        "topic": short(topic.get("id")),
        "field": (topic.get("field") or {}).get("display_name"),
        "venue": (loc.get("source") or {}).get("display_name"),
        "authors": [((a or {}).get("author") or {}).get("display_name") or ""
                    for a in (r.get("authorships") or [])][:20],
        "authorships": [authorship(a) for a in (r.get("authorships") or [])[:20]],
        "abstract": abstract_text(r.get("abstract_inverted_index")),
        "oa_status": (r.get("open_access") or {}).get("oa_status"),
        "license": best.get("license"),
        "landing_url": loc.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else None),
        "locations": locations,
        "pmcid": ids.get("pmcid"),
        "type": r.get("type"),
    }


def read_ids(path: Path) -> set[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return {line.strip() for line in f if line.strip()}


def write_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for i in ids:
            f.write(i + "\n")


def read_metas(path: Path):
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def list_files() -> list[str]:
    fs = pafs.S3FileSystem(anonymous=True, region="us-east-1")
    infos = fs.get_file_info(pafs.FileSelector(f"{BUCKET}/{PREFIX}", recursive=True))
    return sorted(i.path for i in infos if i.path.endswith(".parquet"))


def scan_file(path: str, wanted_path: str, out_dir: str) -> tuple[str, int]:
    """Worker: one Parquet file -> one JSONL.gz of matching papers. Skips work already done."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / (path.replace("/", "__") + ".jsonl.gz")
    if out.exists():
        return path, -1
    ids = pa.array(sorted("https://openalex.org/" + i for i in read_ids(Path(wanted_path))))
    fs = pafs.S3FileSystem(anonymous=True, region="us-east-1")
    found = 0
    tmp = out.with_suffix(".part")
    with fs.open_input_file(path) as fh, gzip.open(tmp, "wt") as w:
        pf = pq.ParquetFile(fh)
        names = set(pf.schema_arrow.names)
        cols = [c for c in COLUMNS if c in names]
        for rg in range(pf.metadata.num_row_groups):
            mask = pc.is_in(pf.read_row_group(rg, columns=["id"]).column("id"), value_set=ids)
            if not pc.any(mask).as_py():
                continue
            table = pf.read_row_group(rg, columns=cols).filter(mask)
            for row in table.to_pylist():
                w.write(json.dumps(row_to_meta(row), separators=(",", ":")) + "\n")
                found += 1
    tmp.rename(out)
    return path, found


def extract(ids_path: Path, out_path: Path, workers: int, work_dir: Path) -> int:
    work_dir.mkdir(parents=True, exist_ok=True)
    files = list_files()
    print(f"{len(files)} parquet files; {len(read_ids(ids_path))} wanted ids", flush=True)
    total = done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(scan_file, f, str(ids_path), str(work_dir)) for f in files]
        for fut in as_completed(futs):
            _, n = fut.result()
            done += 1
            total += max(n, 0)
            if done % 25 == 0 or done == len(files):
                print(f"{done}/{len(files)} files, {total} papers, {time.time() - t0:.0f}s", flush=True)
    seen: set[str] = set()
    with gzip.open(out_path, "wt") as w:
        for part in sorted(work_dir.glob("*.jsonl.gz")):
            with gzip.open(part, "rt") as f:
                for line in f:
                    oid = json.loads(line)["openalex_id"]
                    if oid not in seen:
                        seen.add(oid)
                        w.write(line)
    return len(seen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--ids", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ex.add_argument("--work-dir", type=Path, default=Path("snapshot-parts"))
    args = parser.parse_args()
    n = extract(args.ids, args.out, args.workers, args.work_dir)
    print(f"wrote {n} papers to {args.out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
