#!/usr/bin/env python
"""Explicitly repair derived search indices from existing vectors and source rows.

This command never writes to Description Tree SQLite or uploaded source files.
It creates and verifies a full index backup before atomically replacing the
index directory. It is intentionally not called during service startup.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import hnswlib
import numpy as np

from smart_city_agentic_tree_rag.embedding import EmbeddingService
from smart_city_agentic_tree_rag.retrieval.bm25_index import BM25Index
from smart_city_agentic_tree_rag.retrieval.hnsw_index import HNSWIndex


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_manifest(path: Path) -> dict[str, str]:
    return {str(file.relative_to(path)): file_hash(file)
            for file in sorted(path.rglob("*")) if file.is_file()}


def load_rows(db_path: Path) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in conn.execute(
            "SELECT node_id, description, modality, representation_refs, pointers, metadata "
            "FROM description_nodes ORDER BY node_id"
        )]
    finally:
        conn.close()
    if not rows:
        raise RuntimeError("Description Tree database contains no nodes.")
    for row in rows:
        row["representation_refs"] = json.loads(row["representation_refs"] or "{}")
        row["pointers"] = json.loads(row["pointers"] or "[]")
        row["metadata"] = json.loads(row["metadata"] or "{}")
        if not row["description"].strip():
            raise ValueError(f"Description Tree node {row['node_id']} has an empty description.")
    return rows


def old_vectors(index_dir: Path, modality: str) -> tuple[dict[str, np.ndarray], set[str]]:
    base = index_dir / f"hnsw_{modality}.bin"
    meta_path = Path(str(base) + ".meta")
    if not base.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Existing HNSW files are incomplete for {modality!r}.")
    with meta_path.open("rb") as stream:
        meta = pickle.load(stream)
    if not meta.get("use_hnsw"):
        raise RuntimeError(f"Existing {modality!r} index is not persisted as HNSW.")
    if len(meta["node_ids"]) != meta["counter"]:
        raise RuntimeError(f"Existing {modality!r} HNSW node metadata is inconsistent.")
    index = hnswlib.Index(space="cosine", dim=int(meta["dim"]))
    index.load_index(str(base))
    if index.get_current_count() != meta["counter"]:
        raise RuntimeError(f"Existing {modality!r} native HNSW count differs from metadata.")
    labels = np.arange(meta["counter"], dtype=np.int64)
    vectors = index.get_items(labels) if len(labels) else np.empty((0, int(meta["dim"])), np.float32)
    mapping = {}
    for node_id, vector in zip(meta["node_ids"], vectors):
        if node_id in mapping:
            raise RuntimeError(f"Existing {modality!r} index contains duplicate node ID {node_id}.")
        if node_id not in meta.get("deleted", set()):
            mapping[node_id] = vector.astype(np.float32)
    return mapping, set(meta.get("deleted", set()))


def write_hnsw(path: Path, node_ids: list[str], vectors: np.ndarray) -> None:
    if not node_ids or vectors.ndim != 2 or vectors.shape[0] != len(node_ids):
        raise ValueError(f"Cannot write invalid HNSW content for {path.name}.")
    if not np.isfinite(vectors).all():
        raise ValueError(f"HNSW vectors contain non-finite values: {path.name}.")
    index = HNSWIndex(dim=int(vectors.shape[1]), max_elements=max(100_000, len(node_ids) + 1),
                      persist_path=str(path))
    index.add_batch(node_ids, vectors)
    index.save()
    if index.size != len(node_ids) or set(index._node_ids) != set(node_ids):
        raise RuntimeError(f"Written HNSW coverage validation failed for {path.name}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    db_path = args.db.resolve()
    index_dir = args.index_dir.resolve()
    backup_dir = args.backup_dir.resolve()
    audit_path = args.audit.resolve()
    if not db_path.is_file() or not index_dir.is_dir():
        raise FileNotFoundError("Description Tree database or index directory does not exist.")
    if audit_path.exists():
        raise FileExistsError("Audit destination already exists; refusing to overwrite it.")
    source_db_hash = file_hash(db_path)
    original_manifest = tree_manifest(index_dir)
    rows = load_rows(db_path)
    row_by_id = {row["node_id"]: row for row in rows}
    if len(row_by_id) != len(rows):
        raise RuntimeError("Description Tree contains duplicate node IDs.")
    expected = {
        modality: {row["node_id"] for row in rows if modality in row["representation_refs"]}
        for modality in ("text", "geo", "image")
    }
    if set().union(*expected.values()) != set(row_by_id):
        missing = set(row_by_id) - set().union(*expected.values())
        raise RuntimeError(f"Description Tree nodes have no indexed representation: {sorted(missing)}")

    text_vectors, _ = old_vectors(index_dir, "text")
    geo_vectors, _ = old_vectors(index_dir, "geo")
    stale_text_ids = sorted(set(text_vectors) - expected["text"])
    missing_text_ids = sorted(expected["text"] - set(text_vectors))
    if set(geo_vectors) != expected["geo"]:
        raise RuntimeError(
            f"Geo HNSW coverage differs; missing={len(expected['geo'] - set(geo_vectors))}, "
            f"stale={len(set(geo_vectors) - expected['geo'])}. No geometry vectors will be regenerated."
        )

    embedding = EmbeddingService(method="bge")
    for node_id in missing_text_ids:
        text_vectors[node_id] = embedding.encode_one(row_by_id[node_id]["description"])
    text_ids = sorted(expected["text"])
    text_matrix = np.stack([text_vectors[node_id] for node_id in text_ids]).astype(np.float32)
    if text_matrix.shape[1] != embedding.dim:
        raise ValueError(f"Text vector dimension mismatch: index={text_matrix.shape[1]} BGE={embedding.dim}.")

    image_nodes = sorted(expected["image"])
    image_vectors = []
    for node_id in image_nodes:
        image_pointers = [p for p in row_by_id[node_id]["pointers"]
                          if p.get("type") == "image" and p.get("path")]
        if len(image_pointers) != 1:
            raise ValueError(f"Image node {node_id} must have exactly one image source pointer.")
        image_vectors.append(embedding.encode_image(image_pointers[0]["path"]))
    image_matrix = np.stack(image_vectors).astype(np.float32)
    if image_matrix.shape[1] != 512:
        raise ValueError(f"CLIP image vector dimension must be 512, got {image_matrix.shape[1]}.")

    temporary_dir = index_dir.with_name(index_dir.name + ".strict_build_tmp")
    if temporary_dir.exists():
        raise FileExistsError(f"Temporary index directory exists: {temporary_dir}")
    temporary_dir.mkdir(parents=True)
    try:
        bm25 = BM25Index(persist_path=str(temporary_dir / "bm25.pkl"))
        for row in rows:
            bm25.add(row["node_id"], row["description"])
        if set(bm25._docs) != set(row_by_id):
            raise RuntimeError("BM25 did not index every Description Tree node.")
        bm25.save()
        write_hnsw(temporary_dir / "hnsw_text.bin", text_ids, text_matrix)
        write_hnsw(temporary_dir / "hnsw_image.bin", image_nodes, image_matrix)
        shutil.copy2(index_dir / "hnsw_geo.bin", temporary_dir / "hnsw_geo.bin")
        shutil.copy2(index_dir / "hnsw_geo.bin.meta", temporary_dir / "hnsw_geo.bin.meta")

        # Verify the built files using the same strict loaders used by the API.
        for modality, wanted in (("text", expected["text"]),
                                 ("geo", expected["geo"]),
                                 ("image", expected["image"])):
            mapping, _deleted = old_vectors(temporary_dir, modality)
            if set(mapping) != wanted:
                raise RuntimeError(f"Built HNSW {modality!r} node coverage is not exact.")

        backup_dir.parent.mkdir(parents=True, exist_ok=True)
        if backup_dir.exists():
            if tree_manifest(backup_dir) != original_manifest:
                raise RuntimeError("Existing index backup differs from the current index; refusing to proceed.")
        else:
            shutil.copytree(index_dir, backup_dir)
        backup_manifest = tree_manifest(backup_dir)
        if backup_manifest != original_manifest:
            raise RuntimeError("Index backup verification failed; original indices remain untouched.")
        if file_hash(db_path) != source_db_hash:
            raise RuntimeError("Description Tree database changed during index repair; refusing promotion.")

        displaced_dir = index_dir.with_name(index_dir.name + ".strict_old_tmp")
        if displaced_dir.exists():
            raise FileExistsError(f"Refusing to overwrite displaced index directory {displaced_dir}.")
        audit = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "description_tree_db": str(db_path),
            "description_tree_sha256_before_after": source_db_hash,
            "description_tree_nodes": len(rows),
            "backup_dir": str(backup_dir),
            "backup_verified": True,
            "original_index_manifest": original_manifest,
            "new_index_manifest": tree_manifest(temporary_dir),
            "index_node_counts": {"bm25": len(row_by_id),
                                  "text_hnsw": len(expected["text"]),
                                  "geo_hnsw": len(expected["geo"]),
                                  "image_hnsw": len(expected["image"])},
            "stale_text_ids_removed": stale_text_ids,
            "missing_text_ids_encoded_with_configured_bge": missing_text_ids,
            "image_ids_encoded_with_configured_clip": image_nodes,
            "geo_hnsw": "preserved byte-for-byte from the existing index",
            "description_tree_database_modified": False,
            "uploaded_source_files_modified": False,
        }
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(index_dir, displaced_dir)
        try:
            os.replace(temporary_dir, index_dir)
            promoted_manifest = tree_manifest(index_dir)
            if promoted_manifest != audit["new_index_manifest"] or file_hash(db_path) != source_db_hash:
                raise RuntimeError("Post-promotion verification failed.")
            audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            failed_dir = index_dir.with_name(index_dir.name + ".strict_failed_tmp")
            if index_dir.exists() and not failed_dir.exists():
                os.replace(index_dir, failed_dir)
            os.replace(displaced_dir, index_dir)
            raise
        shutil.rmtree(displaced_dir)
        print(json.dumps({key: audit[key] for key in (
            "description_tree_nodes", "backup_dir", "index_node_counts",
            "stale_text_ids_removed", "missing_text_ids_encoded_with_configured_bge",
            "image_ids_encoded_with_configured_clip", "description_tree_database_modified",
        )}, ensure_ascii=False, indent=2))
    except Exception:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        raise


if __name__ == "__main__":
    main()

