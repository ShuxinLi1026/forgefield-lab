"""Names and persistence for individually managed Manual Desk catalogs."""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from langchain_core.documents import Document

_CATALOG_FORMAT = "forgefield-manualdesk-faiss"
_CATALOG_VERSION = 1
_MANAGED_NAME = re.compile(r"ffmd_[A-Za-z0-9_-]{1,100}_[0-9a-f]{32}\Z")


@dataclass(frozen=True)
class SavedCatalog:
    backend: str
    location: str
    name: str


def managed_catalog_name(stem: str, *, milvus: bool = False) -> str:
    characters = r"[A-Za-z0-9_]{1,100}" if milvus else r"[A-Za-z0-9_-]{1,100}"
    if not re.fullmatch(characters, stem):
        allowed = "letters, digits, and underscores" if milvus else "letters, digits, underscores, and hyphens"
        raise ValueError(f"Use 1 to 100 {allowed} in the catalog name stem.")
    return f"ffmd_{stem}_{uuid4().hex}"


def _validate_saved_name(name: str) -> None:
    if not _MANAGED_NAME.fullmatch(name):
        raise ValueError("Enter the exact saved Manual Desk catalog name. Rebuild legacy indexes to manage them here.")


def _faiss_path(catalog: SavedCatalog) -> Path:
    _validate_saved_name(catalog.name)
    path = Path(catalog.location).expanduser().resolve() / f"{catalog.name}.manualdesk.json"
    if path.is_symlink():
        raise ValueError("The saved catalog must be a regular file rather than a symbolic link.")
    return path


def _load_manifest(catalog: SavedCatalog) -> dict:
    path = _faiss_path(catalog)
    try:
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as error:
        raise ValueError(f"Saved FAISS catalog not found: {path.name}") from error
    if (not isinstance(payload, dict) or payload.get("format") != _CATALOG_FORMAT
            or payload.get("version") != _CATALOG_VERSION or payload.get("name") != catalog.name):
        raise ValueError("This file is not a supported Manual Desk FAISS catalog.")
    return payload


def save_faiss_catalog(
    catalog: SavedCatalog, embedding_model: str, chat_model: str, chunks: list[Document], vectors: list[list[float]],
) -> None:
    """Write a complete, data-only catalog with a single atomic file replacement."""
    path = _faiss_path(catalog)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": _CATALOG_FORMAT,
        "version": _CATALOG_VERSION,
        "name": catalog.name,
        "embedding_model": embedding_model,
        "chat_model": chat_model,
        "documents": [chunk.model_dump(exclude_none=True) for chunk in chunks],
        "vectors": vectors,
    }
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_faiss_catalog(catalog: SavedCatalog) -> tuple[str, str, list[Document], list[list[float]]]:
    """Validate JSON data before using it to construct a fresh native FAISS index."""
    payload = _load_manifest(catalog)
    embedding_model = payload.get("embedding_model")
    chat_model = payload.get("chat_model")
    documents = payload.get("documents")
    vectors = payload.get("vectors")
    if not all(isinstance(model, str) and model.strip() for model in (embedding_model, chat_model)):
        raise ValueError("Saved catalog has missing model names.")
    if not isinstance(documents, list) or not isinstance(vectors, list) or not documents or len(documents) != len(vectors):
        raise ValueError("Saved catalog needs matching documents and vectors.")
    dimension = len(vectors[0]) if isinstance(vectors[0], list) else 0
    if not dimension:
        raise ValueError("Saved catalog vectors cannot be empty.")
    for row in vectors:
        if (not isinstance(row, list) or len(row) != dimension
                or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 3.402823466e38
                       for value in row)):
            raise ValueError("Saved catalog vectors must have a consistent dimension and finite float32 values.")
    chunks = [Document.model_validate(document) for document in documents]
    if any(not chunk.page_content.strip() for chunk in chunks):
        raise ValueError("Saved catalog contains an empty passage.")
    return embedding_model, chat_model, chunks, vectors


def delete_saved_catalog(catalog: SavedCatalog, confirmation: str) -> None:
    """Delete only the exact saved catalog identified by the scope and typed name."""
    _validate_saved_name(catalog.name)
    if confirmation != f"DELETE {catalog.name}":
        raise ValueError(f"Type DELETE {catalog.name} to confirm deletion of this catalog.")
    if catalog.backend == "faiss":
        _load_manifest(catalog)
        _faiss_path(catalog).unlink()
    elif catalog.backend == "chroma":
        import chromadb

        directory = Path(catalog.location).expanduser().resolve()
        if not (directory / "chroma.sqlite3").is_file():
            raise ValueError("The selected Chroma folder has no persisted catalogs.")
        chromadb.PersistentClient(path=str(directory)).delete_collection(catalog.name)
    elif catalog.backend == "milvus":
        from pymilvus import MilvusClient

        client = MilvusClient(uri=catalog.location, timeout=8)
        try:
            if not client.has_collection(catalog.name, timeout=8):
                raise ValueError("The selected Milvus collection does not exist.")
            client.drop_collection(catalog.name, timeout=8)
        finally:
            client.close()
    else:
        raise ValueError("Select a persisted catalog backend for deletion.")
