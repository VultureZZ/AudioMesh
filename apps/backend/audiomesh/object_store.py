"""S3-compatible object storage with a local filesystem fallback."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import Optional
from urllib.parse import quote


def normalize_object_key(key: str) -> str:
    raw = (key or "").strip()
    if not raw or raw.startswith("/") or "\\" in raw:
        raise ValueError("Object key must be a relative POSIX path")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("Object key must not contain '.' or '..'")
    return path.as_posix()


class LocalObjectStore:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = (root or Path(os.getenv("OBJECT_STORE_DIR", "outputs/object-store"))).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        safe = normalize_object_key(key)
        path = (self.root / safe).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError("Object key escapes the storage root")
        return path

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return normalize_object_key(key)

    def get_bytes(self, key: str) -> bytes:
        return self._path_for(key).read_bytes()

    def presign_put(self, key: str, expires_seconds: int = 900) -> str:
        safe = normalize_object_key(key)
        return f"/api/v1/storage/local/{quote(safe)}"

    def presign_get(self, key: str, expires_seconds: int = 900) -> str:
        safe = normalize_object_key(key)
        return f"/api/v1/storage/local/{quote(safe)}"


class S3ObjectStore:
    def __init__(self) -> None:
        import boto3

        self.bucket = os.environ["S3_BUCKET"]
        self._client = boto3.client(
            "s3",
            endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
            aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
            aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
            region_name=os.getenv("S3_REGION", "us-east-1"),
        )

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        safe = normalize_object_key(key)
        self._client.put_object(Bucket=self.bucket, Key=safe, Body=data, ContentType=content_type)
        return safe

    def get_bytes(self, key: str) -> bytes:
        safe = normalize_object_key(key)
        response = self._client.get_object(Bucket=self.bucket, Key=safe)
        return response["Body"].read()

    def presign_put(self, key: str, expires_seconds: int = 900) -> str:
        safe = normalize_object_key(key)
        return self._client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": safe},
            ExpiresIn=expires_seconds,
        )

    def presign_get(self, key: str, expires_seconds: int = 900) -> str:
        safe = normalize_object_key(key)
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": safe},
            ExpiresIn=expires_seconds,
        )


def get_object_store():
    if os.getenv("S3_BUCKET"):
        return S3ObjectStore()
    return LocalObjectStore()


object_store = get_object_store()
