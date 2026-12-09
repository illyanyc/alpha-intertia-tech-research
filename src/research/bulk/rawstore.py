"""Raw-file storage: PDFs, HTML snapshots, figures, datasets, and Parquet vector snapshots.

Objects are content-addressed (``raw/sha256/aa/bb/<sha256>.<ext>``), so identical bytes from two sources are
stored once, and immutable. Two backends behind one interface: a local directory, and any S3-compatible
bucket (DigitalOcean Spaces in production). The bucket is private; reads go through the API, which streams
local objects and hands out short-lived presigned URLs for S3 objects.
"""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import BaseModel

from research.config import Settings

PRESIGN_SECONDS = 900
EXT_BY_TYPE = {"application/pdf": "pdf", "text/html": "html", "application/vnd.apache.parquet": "parquet"}


class RawObject(BaseModel):
    key: str
    sha256: str
    size: int
    content_type: str


class SignedUrl(BaseModel):
    url: str
    expires_at: datetime


def content_key(data: bytes, content_type: str, prefix: str = "raw") -> tuple[str, str]:
    digest = hashlib.sha256(data).hexdigest()
    ext = EXT_BY_TYPE.get(content_type.split(";")[0].strip()) or (mimetypes.guess_extension(content_type) or ".bin")[1:]
    return f"{prefix}/sha256/{digest[:2]}/{digest[2:4]}/{digest}.{ext}", digest


class RawStore(Protocol):
    backend: str

    async def put(self, data: bytes, content_type: str, *, prefix: str = "raw") -> RawObject: ...
    async def put_at(self, key: str, data: bytes, content_type: str) -> RawObject: ...
    async def get(self, key: str) -> bytes: ...
    async def exists(self, key: str) -> bool: ...
    async def signed_url(self, key: str, seconds: int = PRESIGN_SECONDS) -> SignedUrl | None: ...


def _safe_key(key: str) -> str:
    if key.startswith("/") or ".." in key.split("/"):
        raise ValueError(f"unsafe object key {key!r}")
    return key


class LocalRawStore:
    backend = "local"

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / _safe_key(key)

    async def put(self, data: bytes, content_type: str, *, prefix: str = "raw") -> RawObject:
        key, digest = content_key(data, content_type, prefix)
        path = self._path(key)
        if not path.exists():
            await self._write(path, data)
        return RawObject(key=key, sha256=digest, size=len(data), content_type=content_type)

    async def put_at(self, key: str, data: bytes, content_type: str) -> RawObject:
        await self._write(self._path(key), data)
        return RawObject(key=key, sha256=hashlib.sha256(data).hexdigest(), size=len(data), content_type=content_type)

    @staticmethod
    async def _write(path: Path, data: bytes) -> None:
        def write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(path)

        await asyncio.to_thread(write)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._path(key).read_bytes)

    async def exists(self, key: str) -> bool:
        return self._path(key).exists()

    async def signed_url(self, key: str, seconds: int = PRESIGN_SECONDS) -> SignedUrl | None:
        return None  # local objects are streamed by the API


class S3RawStore:
    """Any S3-compatible bucket. Private ACL on every object; presigned GET URLs for reads."""

    backend = "s3"

    def __init__(self, *, endpoint: str, region: str, bucket: str, key_id: str, secret: str,
                 client: Any | None = None) -> None:
        self.bucket = bucket
        self._s3 = client or boto3.client(
            "s3", endpoint_url=endpoint, region_name=region, aws_access_key_id=key_id,
            aws_secret_access_key=secret, config=Config(signature_version="s3v4", retries={"max_attempts": 5}),
        )

    async def put(self, data: bytes, content_type: str, *, prefix: str = "raw") -> RawObject:
        key, digest = content_key(data, content_type, prefix)
        if not await self.exists(key):
            await self._put(key, data, content_type, digest)
        return RawObject(key=key, sha256=digest, size=len(data), content_type=content_type)

    async def put_at(self, key: str, data: bytes, content_type: str) -> RawObject:
        digest = hashlib.sha256(data).hexdigest()
        await self._put(_safe_key(key), data, content_type, digest)
        return RawObject(key=key, sha256=digest, size=len(data), content_type=content_type)

    async def _put(self, key: str, data: bytes, content_type: str, digest: str) -> None:
        await asyncio.to_thread(self._s3.put_object, Bucket=self.bucket, Key=key, Body=data,
                                ContentType=content_type, ACL="private", Metadata={"sha256": digest})

    async def get(self, key: str) -> bytes:
        obj = await asyncio.to_thread(self._s3.get_object, Bucket=self.bucket, Key=_safe_key(key))
        return await asyncio.to_thread(obj["Body"].read)

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(self._s3.head_object, Bucket=self.bucket, Key=_safe_key(key))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    async def signed_url(self, key: str, seconds: int = PRESIGN_SECONDS) -> SignedUrl | None:
        url = await asyncio.to_thread(self._s3.generate_presigned_url, "get_object",
                                      Params={"Bucket": self.bucket, "Key": _safe_key(key)}, ExpiresIn=seconds)
        return SignedUrl(url=url, expires_at=datetime.now(UTC) + timedelta(seconds=seconds))


def raw_store_from_settings(settings: Settings) -> RawStore:
    if settings.raw_store == "s3":
        if not (settings.spaces_bucket and settings.spaces_key_id and settings.spaces_secret_key):
            raise RuntimeError("RAW_STORE=s3 needs SPACES_BUCKET, SPACES_KEY_ID and SPACES_SECRET_KEY")
        return S3RawStore(
            endpoint=settings.spaces_endpoint or f"https://{settings.spaces_region}.digitaloceanspaces.com",
            region=settings.spaces_region, bucket=settings.spaces_bucket,
            key_id=settings.spaces_key_id.get_secret_value(), secret=settings.spaces_secret_key.get_secret_value(),
        )
    return LocalRawStore(settings.state_dir / "raw")
