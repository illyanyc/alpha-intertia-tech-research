"""Reference data packs: per-corpus benchmark data shipped into notebook jobs and named in prompts.

A pack is ``sandbox/data/<corpus>/``: ``CATALOG.md`` (the text agents see), a Python package the notebook
imports (shipped as job files, because the sandbox has no network and the sandbox droplet only gets code
through a manual sync), ``cards/`` (data cards ingested into the corpus as citable sources), and the
package's ``data/sources.toml`` (every source key, URL, and license; ``research-seed-ingest --pack``).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from pydantic import BaseModel, Field

PACKS_DIR = Path(__file__).resolve().parents[2] / "sandbox" / "data"
SHIPPED_SUFFIXES = {".py", ".json", ".toml", ".md"}
MAX_PACK_BYTES = 2_000_000


class PackSource(BaseModel):
    key: str = Field(validation_alias="id")  # `id` in the TOML: secret scanners flag `key = "..."` lines
    shelf: str
    title: str
    license: str
    url: str | None = None
    upstream: str | None = None
    path: str | None = None  # data card, relative to the pack root
    ingest: bool = True
    aliases: list[str] = Field(default_factory=list)  # how an agenda names it: "Kundur", "IEEE 39-bus"


@dataclass(frozen=True)
class DataPack:
    corpus: str
    root: Path
    package: str

    @property
    def catalog(self) -> str:
        return (self.root / "CATALOG.md").read_text().strip()

    def sources(self) -> list[PackSource]:
        raw = tomllib.loads((self.root / self.package / "data" / "sources.toml").read_text())
        return [PackSource.model_validate(s) for s in raw["sources"]]

    def job_files(self) -> dict[str, str]:
        """The package as job files (relative path -> text), importable from the job's working directory."""
        pkg = self.root / self.package
        files = {str(p.relative_to(self.root)): p.read_text() for p in sorted(pkg.rglob("*"))
                 if p.is_file() and p.suffix in SHIPPED_SUFFIXES and "__pycache__" not in p.parts}
        if sum(len(t) for t in files.values()) > MAX_PACK_BYTES:
            raise ValueError(f"reference pack {self.corpus} exceeds {MAX_PACK_BYTES} bytes")
        return files


@cache
def pack_for(corpus: str, root: Path = PACKS_DIR) -> DataPack | None:
    """The pack for a corpus id, or None. The package is the one directory holding ``__init__.py``."""
    base = root / corpus
    if not (base / "CATALOG.md").exists():
        return None
    packages = [p.parent.name for p in base.glob("*/__init__.py")]
    if len(packages) != 1:
        raise ValueError(f"reference pack {corpus} must hold exactly one package, found {packages}")
    return DataPack(corpus=corpus, root=base, package=packages[0])


def catalog_for(corpus: str | None) -> str | None:
    pack = pack_for(corpus) if corpus else None
    return pack.catalog if pack else None


def job_files_for(corpus: str) -> dict[str, str]:
    pack = pack_for(corpus)
    return pack.job_files() if pack else {}


def named_sources(corpus: str | None, text: str) -> list[PackSource]:
    """The pack's data-card sources that ``text`` names, by key or alias (case-insensitive, whole words),
    in the pack's order. The research step must retrieve each one, whatever queries the model writes."""
    pack = pack_for(corpus) if corpus else None
    if pack is None or not text:
        return []
    out = []
    for src in pack.sources():
        if not src.path:
            continue
        names = [src.key, *src.aliases]
        if any(re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text, re.IGNORECASE) for n in names):
            out.append(src)
    return out

