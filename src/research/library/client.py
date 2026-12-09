"""The one seam between the Library page and whatever holds the documents.

Every method maps to one endpoint of the fixed shape. ``StoreLibraryClient`` implements it over Turbopuffer
and the discovery log until the bulk-ingest backend lands; switching is a change to ``create_app`` only.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from research.library.models import DocumentDetail, DocumentPage, DocumentQuery, JobSummary, WantedPage


class JobActionRefused(Exception):
    """The backend cannot pause or resume this job (finished, or not a pausable job)."""


@dataclass(frozen=True, slots=True)
class RawFile:
    """Stored bytes, always streamed through the local API: the page never sees a bucket URL."""

    filename: str
    content_type: str
    size: int
    body: AsyncIterator[bytes]


class LibraryClient(Protocol):
    async def list_documents(self, query: DocumentQuery) -> DocumentPage: ...

    async def get_document(self, doc_id: str, corpus: str | None, include_vectors: bool = False
                           ) -> DocumentDetail | None: ...

    async def raw(self, doc_id: str, corpus: str | None) -> RawFile | None: ...

    async def jobs(self) -> list[JobSummary]: ...

    async def job(self, job_id: str) -> JobSummary | None: ...

    async def pause_job(self, job_id: str) -> JobSummary: ...

    async def resume_job(self, job_id: str) -> JobSummary: ...

    async def wanted(self, corpus: str | None, hop: int | None, limit: int, cursor: str | None) -> WantedPage: ...
