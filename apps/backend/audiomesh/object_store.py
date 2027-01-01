"""S3-compatible object storage with a local filesystem fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote


class LocalObjectStore:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = root or Path(os.getenv("OBJECT_STORE_DIR", "outputs/object-store"))
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def presign_put(self, key: str, expires_seconds: int = 900) -> str:
        return f"/api/v1/storage/local/{quote(key)}"

    def presign_get(self, key: str, expires_seconds: int = 900) -> str:
        return f"/api/v1/storage/local/{quote(key)}"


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
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return key

    def presign_put(self, key: str, expires_seconds: int = 900) -> str:
        return self._client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_seconds,
        )

    def presign_get(self, key: str, expires_seconds: int = 900) -> str:
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_seconds,
        )


def get_object_store():
    if os.getenv("S3_BUCKET"):
        return S3ObjectStore()
    return LocalObjectStore()


object_store = get_object_store()
