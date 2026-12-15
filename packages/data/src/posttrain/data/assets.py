"""Content-addressed image assets for materialized datasets.

A materialized dataset stores every image once, as ``assets/<sha256>`` beside its ``data.jsonl``, and its messages
refer to each image as ``posttrain-asset:sha256:<hex>``. The reference carries the digest of the image bytes, so the
dataset's content digest covers every image while ``data.jsonl`` stays small however many pages a dataset holds.

Sources and builders hand images to materialization in one of two shapes, both rewritten to asset references:

* an inline ``data:image/...;base64,...`` URL, for small datasets and tests;
* a ``file://`` URL naming a file inside the typed builder's workspace, so large datasets never pass their image
  bytes through the builder's JSON result.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from posttrain.common import ContractError, JsonValue

ASSET_DIRECTORY = "assets"
ASSET_URL = re.compile(r"^posttrain-asset:sha256:(?P<digest>[0-9a-f]{64})$")
DATA_URL = re.compile(r"^data:image/[a-z0-9.+-]+;base64,(?P<body>[A-Za-z0-9+/=\s]+)$", re.IGNORECASE)
IMAGE_PART_TYPES = frozenset({"image_url", "image"})


def asset_url(digest: str) -> str:
    return f"posttrain-asset:sha256:{digest}"


def asset_digest(url: str) -> str | None:
    """The image digest an asset reference names, or ``None`` when ``url`` is not one."""

    match = ASSET_URL.match(url)
    return match.group("digest") if match else None


def image_part_url(part: Mapping[str, Any]) -> str | None:
    image_url = part.get("image_url")
    url = image_url.get("url") if isinstance(image_url, Mapping) else None
    return url if isinstance(url, str) else None


@dataclass(frozen=True, slots=True)
class AssetRecord:
    sha256: str
    size: int

    def to_payload(self) -> dict[str, JsonValue]:
        return {"sha256": self.sha256, "size": self.size}


def asset_list_digest(records: tuple[AssetRecord, ...] | list[AssetRecord]) -> str:
    """One digest over the sorted asset list, so a lock pins the exact file set."""

    lines = "".join(f"{record.sha256} {record.size}\n" for record in sorted(records, key=lambda item: item.sha256))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def manifest_assets(records: list[AssetRecord]) -> dict[str, JsonValue]:
    ordered = sorted(records, key=lambda item: item.sha256)
    return {
        "directory": ASSET_DIRECTORY,
        "count": len(ordered),
        "bytes": sum(record.size for record in ordered),
        "digest": asset_list_digest(ordered),
        "files": [record.to_payload() for record in ordered],
    }


def read_manifest_assets(manifest: Mapping[str, Any]) -> tuple[AssetRecord, ...]:
    """The asset list a dataset manifest records; empty for a dataset without images."""

    section = manifest.get("assets")
    if section is None:
        return ()
    if not isinstance(section, Mapping) or section.get("directory") != ASSET_DIRECTORY:
        raise ContractError("dataset manifest assets section is invalid")
    files = section.get("files")
    if not isinstance(files, list):
        raise ContractError("dataset manifest assets must list their files")
    records: list[AssetRecord] = []
    for item in files:
        digest = item.get("sha256") if isinstance(item, Mapping) else None
        size = item.get("size") if isinstance(item, Mapping) else None
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ContractError("dataset manifest asset digest is invalid")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ContractError("dataset manifest asset size is invalid")
        records.append(AssetRecord(digest, size))
    result = tuple(records)
    if section.get("digest") != asset_list_digest(result) or section.get("count") != len(result):
        raise ContractError("dataset manifest asset list does not match its digest")
    return result


class AssetWriter:
    """Store image bytes content-addressed under one directory and rewrite parts to asset references."""

    def __init__(self, directory: Path, *, builder_workspace: Path | None = None) -> None:
        self.directory = directory
        self.builder_workspace = builder_workspace.resolve() if builder_workspace is not None else None
        self.records: dict[str, AssetRecord] = {}

    def externalize(self, value: Any) -> Any:
        """Return ``value`` with every image part's URL replaced by an asset reference."""

        if isinstance(value, Mapping):
            if value.get("type") in IMAGE_PART_TYPES:
                return self._part(value)
            return {key: self.externalize(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return [self.externalize(item) for item in value]
        return value

    def _part(self, part: Mapping[str, Any]) -> dict[str, Any]:
        url = image_part_url(part)
        if part.get("type") != "image_url" or url is None:
            raise ContractError("dataset images must be OpenAI image_url parts")
        if asset_digest(url) is not None:
            raise ContractError("dataset sources must supply image bytes, not asset references")
        if (match := DATA_URL.match(url)) is not None:
            try:
                data = base64.b64decode(match.group("body"), validate=False)
            except (binascii.Error, ValueError) as error:
                raise ContractError("dataset image data URL is not valid base64") from error
        elif url.startswith("file://"):
            data = self._workspace_file(url).read_bytes()
        else:
            raise ContractError(
                "dataset images must be base64 data:image URLs, or file:// URLs inside a typed builder's workspace"
            )
        return {**part, "image_url": {**dict(part["image_url"]), "url": self.add(data)}}

    def add(self, data: bytes) -> str:
        """Store one image's bytes and return its asset reference."""

        if not data:
            raise ContractError("dataset image is empty")
        digest = hashlib.sha256(data).hexdigest()
        if digest not in self.records:
            self.directory.mkdir(parents=True, exist_ok=True)
            target = self.directory / digest
            if not target.exists():
                temporary = target.with_name(f".{digest}.partial")
                temporary.write_bytes(data)
                os.replace(temporary, target)
            self.records[digest] = AssetRecord(digest, len(data))
        return asset_url(digest)

    def _workspace_file(self, url: str) -> Path:
        if self.builder_workspace is None:
            raise ContractError("file:// images are accepted only from a typed builder's workspace")
        parsed = urlparse(url)
        path = Path(unquote(parsed.path))
        if parsed.netloc or not path.is_absolute():
            raise ContractError(f"dataset image file URL must be an absolute local path: {url}")
        if path.is_symlink() or not path.is_file():
            raise ContractError(f"dataset image file is missing or not a regular file: {path}")
        resolved = path.resolve()
        if not resolved.is_relative_to(self.builder_workspace):
            raise ContractError(f"dataset image file is outside the builder workspace: {path}")
        return resolved


def verify_assets(directory: Path, records: tuple[AssetRecord, ...], *, hash_bytes: bool) -> None:
    """Check every recorded asset exists with its size and, when asked, its digest."""

    for record in records:
        path = directory / record.sha256
        if path.is_symlink() or not path.is_file() or path.stat().st_size != record.size:
            raise ContractError(f"dataset asset is missing or changed: {record.sha256}")
        if hash_bytes and file_sha256(path) != record.sha256:
            raise ContractError(f"dataset asset digest mismatch: {record.sha256}")


def locked_asset_files(directory: Path, list_digest: str) -> tuple[Path, ...]:
    """The files of a packaged asset directory, once it holds exactly the images ``list_digest`` locks."""

    paths = tuple(sorted(directory.iterdir())) if directory.is_dir() and not directory.is_symlink() else ()
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ContractError("packaged dataset assets must be regular files")
    if asset_list_digest([AssetRecord(path.name, path.stat().st_size) for path in paths]) != list_digest:
        raise ContractError("packaged dataset assets differ from their lock")
    for path in paths:
        if file_sha256(path) != path.name:
            raise ContractError(f"packaged dataset asset differs from its digest: {path.name}")
    return paths


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_asset_url(url: str, asset_root: Path | None) -> str:
    """Turn an asset reference into a ``file://`` URL under ``asset_root``; other URLs pass through."""

    digest = asset_digest(url)
    if digest is None:
        return url
    if asset_root is None:
        raise ContractError("dataset image refers to an asset, but the dataset has no asset directory")
    return (asset_root / digest).resolve().as_uri()


ASSET_ROOT_METADATA = "asset_root"


def dataset_asset_root(metadata: Mapping[str, Any]) -> Path | None:
    """The asset directory of a dataset: its ``asset_root`` metadata, or the one beside its materialized data.

    A dataset assembled inside a job (for example from private rows that must not be packed into a job image)
    stores its images with an ``AssetWriter`` and names that directory in ``asset_root``.
    """

    explicit = metadata.get(ASSET_ROOT_METADATA)
    if isinstance(explicit, str) and explicit:
        return Path(explicit)
    path = metadata.get("materialized_path")
    return Path(path).parent / ASSET_DIRECTORY if isinstance(path, str) and path else None


__all__ = [
    "ASSET_DIRECTORY",
    "ASSET_ROOT_METADATA",
    "AssetRecord",
    "AssetWriter",
    "asset_digest",
    "asset_list_digest",
    "asset_url",
    "dataset_asset_root",
    "file_sha256",
    "image_part_url",
    "locked_asset_files",
    "manifest_assets",
    "read_manifest_assets",
    "resolve_asset_url",
    "verify_assets",
]
