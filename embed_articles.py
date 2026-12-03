"""Embed FineWiki shards via a running TEI server (one dense vector per article).

The companion to `embed_sections.py`, which produces one vector per section
via late-chunking ColBERT. This module is the simpler dense path: each
article goes to TEI as a truncated document, gets back a single pooled vector.

Usage:
  python embed_articles.py --cache-dir /path/to/hf-cache --output /path/to/embeddings \\
      --wiki enwiki --model-subdir qwen3-embedding-0.6b --dimensions 1024

For title embeddings, add: --text-column title --output-suffix title --character-cap 256
"""

from __future__ import annotations

import argparse
import asyncio
import struct
import time
from itertools import batched
from pathlib import Path

import httpx
import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from usearchwiki import Shard, load_lang
from usearchwiki.finewiki import atomic_output


def select_shards(all_shards: list[Shard], gpu_id: int, world_size: int) -> list[Shard]:
    return [shard for index, shard in enumerate(all_shards) if index % world_size == gpu_id]


async def embed_texts(
    client: httpx.AsyncClient,
    url: str,
    texts: list[str | None],
    batch_size: int,
    concurrency: int,
    character_cap: int,
    dimensions: int,
) -> tuple[npt.NDArray[np.float16], dict[str, float]]:
    """Embed `texts` via TEI in input order; empty inputs map to zero rows."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    output = np.zeros((len(texts), dimensions), dtype=np.float16)
    inputs = batched(
        ((row, text[:character_cap]) for row, text in enumerate(texts) if text), batch_size
    )

    async def embed_requests() -> None:
        for chunk in inputs:
            rows, documents = zip(*chunk, strict=True)
            response = await client.post(
                url, json={"inputs": documents, "truncate": True}, timeout=600.0
            )
            response.raise_for_status()
            vectors = np.asarray(response.json(), dtype=np.float16)
            if vectors.shape != (len(rows), dimensions):
                raise ValueError(
                    f"TEI returned {vectors.shape} for {len(rows)} × {dimensions} embeddings"
                )
            output[list(rows)] = vectors

    started = time.monotonic()
    async with asyncio.TaskGroup() as workers:
        for _ in range(concurrency):
            workers.create_task(embed_requests())
    elapsed = time.monotonic() - started

    return output, {
        "embed_seconds": elapsed,
        "n_docs": len(texts),
        "n_nonempty": sum(bool(text) for text in texts),
    }


async def run(args: argparse.Namespace) -> None:
    output_root = Path(args.output) / args.model_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    suffix = f".{args.output_suffix}" if args.output_suffix else ""

    shards = load_lang(args.cache_dir, args.wiki)
    owned = select_shards(shards, args.gpu_id, args.world_size)
    pending = [
        shard
        for shard in owned
        if not (output_root / shard.wikiname / f"{shard.stem}{suffix}.f16bin").exists()
    ]
    print(
        f"[gpu{args.gpu_id} TEI col={args.text_column} suffix='{args.output_suffix}'] "
        f"{len(owned)} owned, {len(pending)} pending @ {args.url}",
        flush=True,
    )
    if not pending:
        return

    started = time.monotonic()
    total_docs = 0

    async with httpx.AsyncClient() as probe:
        try:
            response = await probe.get(args.url.rsplit("/", 1)[0] + "/health", timeout=10.0)
            response.raise_for_status()
        except Exception as error:
            raise SystemExit(f"TEI not reachable at {args.url}: {error}") from error

    async with httpx.AsyncClient() as client:
        for shard in pending:
            wiki_dir = output_root / shard.wikiname
            wiki_dir.mkdir(parents=True, exist_ok=True)
            vector_path = wiki_dir / f"{shard.stem}{suffix}.f16bin"

            with (
                atomic_output(vector_path) as temporary,
                pq.ParquetFile(shard.path) as source,
                temporary.open("wb") as output,
            ):
                rows = source.metadata.num_rows
                output.write(struct.pack("<II", rows, args.dimensions))
                nonempty = 0
                embed_seconds = 0.0
                for batch in source.iter_batches(
                    columns=[args.text_column], batch_size=args.batch_size * args.concurrency
                ):
                    embeddings, stats = await embed_texts(
                        client,
                        args.url,
                        batch.column(0).to_pylist(),
                        batch_size=args.batch_size,
                        concurrency=args.concurrency,
                        character_cap=args.character_cap,
                        dimensions=args.dimensions,
                    )
                    embeddings.tofile(output)
                    nonempty += stats["n_nonempty"]
                    embed_seconds += stats["embed_seconds"]
            total_docs += rows
            docs_per_second = rows / max(embed_seconds, 1e-3)
            print(
                f"[gpu{args.gpu_id} TEI] {shard.wikiname}/{shard.stem}{suffix}: "
                f"{rows} docs ({nonempty} non-empty) "
                f"in {embed_seconds:.1f}s -> {docs_per_second:.0f} doc/s",
                flush=True,
            )

    wall_seconds = time.monotonic() - started
    print(
        f"[gpu{args.gpu_id} TEI] DONE: {total_docs} docs in {wall_seconds:.0f}s "
        f"-> {total_docs / max(wall_seconds, 1):.0f} doc/s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/home/ubuntu/wikiverse-data/hf-cache")
    parser.add_argument("--output", default="/home/ubuntu/wikiverse-data/embeddings")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--wiki", required=True, help="single language code (enwiki, dewiki, etc)")
    parser.add_argument("--url", default="http://localhost:8080/embed")
    parser.add_argument("--batch-size", type=int, default=32, help="docs per HTTP request")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--text-column", default="text", choices=["text", "title"])
    parser.add_argument(
        "--character-cap",
        type=int,
        default=16384,
        help="truncate each input at this many characters (~max_length × 4 for English)",
    )
    parser.add_argument(
        "--output-suffix",
        default="body",
        help="filename suffix, e.g. 'body' or 'title'",
    )
    parser.add_argument(
        "--model-subdir",
        default="qwen3-embedding-0.6b",
        help="output goes to {output}/{model-subdir}/, e.g. snowflake-arctic-embed-l-v2.0",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=1024,
        help="embedding dimensionality (1024 Qwen3/arctic, 768 nomic, 4096 e5-mistral)",
    )
    args = parser.parse_args()
    if (
        min(args.batch_size, args.concurrency, args.character_cap, args.dimensions, args.world_size)
        < 1
    ):
        parser.error(
            "batch size, concurrency, character cap, dimensions, and world size must be positive"
        )
    if not 0 <= args.gpu_id < args.world_size:
        parser.error("GPU ID must be within the world size")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
