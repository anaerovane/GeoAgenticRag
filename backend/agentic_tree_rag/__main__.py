from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from .agent import AnthropicCompatibleModel, DemoDecisionModel, NodeAgent, OpenAICompatibleModel
from .planner import ModelPlanner, TemplatePlanner
from .retrieval import EmptyRetriever
from .runtime import RetrievalRuntime
from .file_backend import DuckDBCSVBackend
from .geojson_backend import GeoJSONBackend


async def main() -> None:
    # Load project-local secrets/config without requiring dotenv as a dependency.
    env_file = Path.cwd() / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    parser = argparse.ArgumentParser(description="Run the Agentic Tree RAG scaffold")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--describe-csv", metavar="PATH",
                        help="Profile a real CSV with DuckDB and generate its file-level description tree")
    parser.add_argument("--csv-root", metavar="DIR",
                        help="Generate one LongCat-authored description tree for every CSV under DIR")
    parser.add_argument("--geojson-root", metavar="DIR",
                        help="Generate one LongCat-authored description tree for every GeoJSON under DIR")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Maximum simultaneous LongCat requests for --csv-root (default: 4)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="With --csv-root or --geojson-root, retry failed or unfinished files from the existing manifest")
    args = parser.parse_args()
    backend = os.getenv("AGENT_BACKEND", "demo").lower()
    if backend == "openai":
        model = OpenAICompatibleModel(os.getenv("AGENT_BASE_URL", "http://localhost:8000/v1"),
                                      os.getenv("AGENT_MODEL", "Qwen/Qwen3.5-0.8B"),
                                      os.getenv("AGENT_API_KEY", "local"))
    elif backend == "anthropic":
        model = AnthropicCompatibleModel(os.getenv("AGENT_BASE_URL", "https://api.longcat.chat/anthropic"),
                                         os.getenv("AGENT_MODEL", "longcat2.5preview"),
                                         os.environ["AGENT_API_KEY"])
    elif backend == "longcat-openai":
        planner_model = OpenAICompatibleModel(os.getenv("AGENT_BASE_URL", "https://api.longcat.chat/openai"),
                                              os.getenv("AGENT_MODEL", "LongCat-2.5-Preview"),
                                              os.environ["AGENT_API_KEY"])
        node_model = OpenAICompatibleModel(os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8001/v1"),
                                           os.getenv("QWEN_MODEL", "Qwen/Qwen3.5-0.8B"), "local")
    else:
        model = DemoDecisionModel()
    if args.describe_csv:
        backend = DuckDBCSVBackend()
        try:
            profile = backend.profile_csv(args.describe_csv)
            longcat = OpenAICompatibleModel(
                os.getenv("AGENT_BASE_URL", "https://api.longcat.chat/openai"),
                os.getenv("AGENT_MODEL", "LongCat-2.5-Preview"),
                os.environ["AGENT_API_KEY"],
            )
            tree = await backend.generate_description_tree(profile, longcat)
            print(json.dumps(tree, ensure_ascii=False, indent=2, default=str))
        finally:
            backend.close()
        return
    if args.csv_root:
        if args.concurrency < 1:
            parser.error("--concurrency must be at least 1")
        root = Path(args.csv_root).expanduser().resolve(strict=True)
        paths = sorted(root.rglob("*.csv"))
        if not paths:
            parser.error(f"no CSV files found under {root}")
        longcat = OpenAICompatibleModel(
            os.getenv("AGENT_BASE_URL", "https://api.longcat.chat/openai"),
            os.getenv("AGENT_MODEL", "LongCat-2.5-Preview"),
            os.environ["AGENT_API_KEY"],
        )
        output_dir = Path.cwd() / ".agentic_tree_rag" / "description_trees"
        output_dir.mkdir(parents=True, exist_ok=True)
        backend = DuckDBCSVBackend()
        results: list[dict] = []
        profiles: list[dict] = []
        manifest = output_dir / "manifest.json"
        if args.retry_failed:
            if not manifest.exists():
                parser.error(f"no existing manifest to retry: {manifest}")
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            succeeded = {item["file"] for item in previous if item["status"] == "ok"}
            results = [item for item in previous if item["status"] == "ok"]
            paths = [path for path in paths if str(path) not in succeeded]
            print(f"Retrying {len(paths)} failed or unfinished CSV files", flush=True)
        total = len(results) + len(paths)
        try:
            for index, path in enumerate(paths, 1):
                try:
                    profile = backend.profile_csv(path)
                    profiles.append(profile)
                    print(f"[{index}/{len(paths)}] PROFILED {path}", flush=True)
                except Exception as exc:
                    results.append({"file": str(path), "status": "error", "error": f"{type(exc).__name__}: {exc}"})
                    print(f"[{index}/{len(paths)}] PROFILE ERROR {path}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            backend.close()
        manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        semaphore = asyncio.Semaphore(args.concurrency)

        async def generate_one(profile: dict) -> dict:
            output = output_dir / (profile["duckdb_table"] + ".json")
            if output.exists():
                try:
                    existing = json.loads(output.read_text(encoding="utf-8"))
                    if (existing.get("generation") == "duckdb_profile+longcat"
                            and existing.get("dataset", {}).get("file") == profile["file"]):
                        DuckDBCSVBackend.bind_tree_table(existing, profile["duckdb_table"])
                        output.write_text(json.dumps(existing, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                        return {"file": profile["file"], "status": "ok", "tree": str(output), "resumed": True}
                except (ValueError, KeyError, TypeError):
                    pass
            async with semaphore:
                for attempt in range(1, 3):
                    try:
                        tree = await backend.generate_description_tree(profile, longcat)
                        output.write_text(json.dumps(tree, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                        return {"file": profile["file"], "status": "ok", "tree": str(output)}
                    except Exception as exc:
                        if attempt == 2:
                            return {"file": profile["file"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                        print(f"LONGCAT RETRY {profile['file']}: {type(exc).__name__}: {exc}", flush=True)
            raise AssertionError("unreachable")

        tasks = [asyncio.create_task(generate_one(profile)) for profile in profiles]
        for completed in asyncio.as_completed(tasks):
            item = await completed
            results.append(item)
            manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{len(results)}/{total}] {item['status'].upper()} {item['file']}", flush=True)
        print(f"Wrote {sum(x['status'] == 'ok' for x in results)}/{len(results)} trees; manifest: {manifest}")
        return
    if args.geojson_root:
        if args.concurrency < 1:
            parser.error("--concurrency must be at least 1")
        root = Path(args.geojson_root).expanduser().resolve(strict=True)
        paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.casefold() == ".geojson")
        if not paths:
            parser.error(f"no GeoJSON files found under {root}")
        longcat = OpenAICompatibleModel(
            os.getenv("AGENT_BASE_URL", "https://api.longcat.chat/openai"),
            os.getenv("AGENT_MODEL", "LongCat-2.5-Preview"),
            os.environ["AGENT_API_KEY"],
        )
        output_dir = Path.cwd() / ".agentic_tree_rag" / "description_trees"
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = output_dir / "geojson_manifest.json"
        results: list[dict] = []
        if args.retry_failed:
            if not manifest.exists():
                parser.error(f"no existing manifest to retry: {manifest}")
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            succeeded = {item["file"] for item in previous if item["status"] == "ok"}
            results = [item for item in previous if item["status"] == "ok"]
            paths = [path for path in paths if str(path) not in succeeded]
            print(f"Retrying {len(paths)} failed or unfinished GeoJSON files", flush=True)
        total = len(results) + len(paths)
        profile_limit = asyncio.Semaphore(2)
        model_limit = asyncio.Semaphore(args.concurrency)

        async def process_geojson(path: Path) -> dict:
            try:
                async with profile_limit:
                    profile = await asyncio.to_thread(GeoJSONBackend.profile_geojson, path)
                    print(f"PROFILED {path} ({profile['feature_count']} features)", flush=True)
                stem = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).lower()
                output = output_dir / f"geojson_{stem}_{profile['file_id']}.json"
                if output.exists():
                    existing = json.loads(output.read_text(encoding="utf-8"))
                    if (existing.get("generation") == "geojson_profile+longcat"
                            and existing.get("dataset", {}).get("file") == profile["file"]):
                        return {"file": str(path), "status": "ok", "tree": str(output), "resumed": True}
                async with model_limit:
                    for attempt in range(1, 3):
                        try:
                            tree = await GeoJSONBackend.generate_description_tree(profile, longcat)
                            output.write_text(json.dumps(tree, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                            return {"file": str(path), "status": "ok", "tree": str(output)}
                        except Exception as exc:
                            if attempt == 2:
                                raise
                            print(f"LONGCAT RETRY {path}: {type(exc).__name__}: {exc}", flush=True)
            except Exception as exc:
                return {"file": str(path), "status": "error", "error": f"{type(exc).__name__}: {exc}"}

        tasks = [asyncio.create_task(process_geojson(path)) for path in paths]
        for completed in asyncio.as_completed(tasks):
            item = await completed
            results.append(item)
            manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{len(results)}/{total}] {item['status'].upper()} {item['file']}", flush=True)
        print(f"Wrote {sum(x['status'] == 'ok' for x in results)}/{len(results)} GeoJSON trees; manifest: {manifest}")
        return
    if not args.query:
        parser.error("provide a query or --describe-csv PATH")
    planner = (ModelPlanner(planner_model) if backend == "longcat-openai" else
               ModelPlanner(model) if backend != "demo" else TemplatePlanner())
    runtime = RetrievalRuntime(planner, EmptyRetriever(),
                               NodeAgent(node_model if backend == "longcat-openai" else model))
    print(json.dumps((await runtime.run(args.query)).to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
