"""Measure self-recall@k of a USearch index against the precomputed exact
ground-truth files (`{wiki}/{stem}.body.ground_truth.ibin`).

Samples N article IDs uniformly across the canonical shard walk, queries the
index with their stored vectors (memory-mapped from the same `.f16bin` files),
and compares the returned top-k keys against the exact top-k from the ground
truth. Reports mean recall@k for one or more `ef_search` settings — the
standard recall-vs-speed sweep.

Usage:
  python eval_recall.py \\
      --output /home/ubuntu/WikiVerse \\
      --model-subdir qwen3-embedding-0.6b \\
      --output-suffix body \\
      --index /home/ubuntu/WikiVerse/qwen3-embedding-0.6b/body.safegraphs \\
      --num-queries 10000 --k-recall 10 --k-ndcg 100 \\
      --ef-search 64,128,256,512
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from usearch import Arena, DenseIndex, On

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from usearchwiki import (  # noqa: E402
    CollectionShard,
    discover_collection,
)


def memmap_shard_vectors(shard: CollectionShard, dimensions: int) -> np.ndarray:
    blob = shard.path
    return np.memmap(
        blob,
        dtype=np.float16,
        mode="r",
        offset=8,
        shape=(shard.row_count, dimensions),
    )


def gather_query_vectors(
    shards: list[CollectionShard],
    dimensions: int,
    query_global_ids: np.ndarray,
) -> np.ndarray:
    """Return a `(len(query_global_ids), dimensions)` FP16 array of the
    embeddings for the given global IDs, drawn via memmap from the canonical
    shard walk.
    """
    out = np.empty((len(query_global_ids), dimensions), dtype=np.float16)
    # Index of each query within the per-shard offsets — binary search.
    shard_starts = np.array([s.row_offset for s in shards], dtype=np.int64)
    shard_indices = np.searchsorted(shard_starts, query_global_ids, side="right") - 1
    sort_order = np.argsort(shard_indices, kind="stable")
    sorted_query_indices = shard_indices[sort_order]
    sorted_global_ids = query_global_ids[sort_order]

    cursor = 0
    while cursor < len(sort_order):
        shard_index = int(sorted_query_indices[cursor])
        end = cursor
        while end < len(sort_order) and sorted_query_indices[end] == shard_index:
            end += 1
        shard = shards[shard_index]
        local_rows = sorted_global_ids[cursor:end] - shard.row_offset
        memmap = memmap_shard_vectors(shard, dimensions)
        out[sort_order[cursor:end]] = np.asarray(memmap[local_rows])
        cursor = end
    return out


def gather_ground_truth(
    model_root: Path,
    suffix: str,
    shards: list[CollectionShard],
    query_global_ids: np.ndarray,
    k: int,
) -> np.ndarray:
    """Return `(len(query_global_ids), k)` int32 array of exact top-k indices
    pulled from per-shard `.{suffix}.ground_truth.ibin` files. Assumes the GT
    was stored with at least `k` neighbors per row."""
    out = np.empty((len(query_global_ids), k), dtype=np.int32)
    shard_starts = np.array([s.row_offset for s in shards], dtype=np.int64)
    shard_indices = np.searchsorted(shard_starts, query_global_ids, side="right") - 1
    sort_order = np.argsort(shard_indices, kind="stable")
    sorted_query_indices = shard_indices[sort_order]
    sorted_global_ids = query_global_ids[sort_order]
    cursor = 0
    while cursor < len(sort_order):
        shard_index = int(sorted_query_indices[cursor])
        end = cursor
        while end < len(sort_order) and sorted_query_indices[end] == shard_index:
            end += 1
        shard = shards[shard_index]
        gt_path = model_root / shard.wikiname / f"{shard.stem}.{suffix}.ground_truth.ibin"
        gt_blob = gt_path
        with open(gt_blob, "rb") as file:
            rows, gt_k = struct.unpack("<II", file.read(8))
        if k > gt_k:
            raise SystemExit(f"requested k={k} > stored ground-truth k={gt_k} in {gt_path}")
        gt_memmap = np.memmap(gt_blob, dtype=np.int32, mode="r", offset=8, shape=(rows, gt_k))
        local_rows = sorted_global_ids[cursor:end] - shard.row_offset
        out[sort_order[cursor:end]] = np.asarray(gt_memmap[local_rows, :k])
        cursor = end
    return out


def metrics_at_k(
    expected_keys: np.ndarray,
    actual_keys: np.ndarray,
    k_recall: int,
    k_ndcg: int,
) -> tuple[float, float]:
    """Compute strict Recall@k_recall and binary NDCG@k_ndcg.

    `expected_keys` is the exact top-k_max ground truth (descending
    similarity), `actual_keys` is the predicted top-k_max from the index
    (self-match already removed). Both arrays are
    `(n_queries, k_max)` with `k_max >= max(k_recall, k_ndcg)`.

    Strict recall: predicted top-k_recall key counts iff it appears in GT
    *top-k_recall*. Standard ANN-Benchmarks definition.

    Binary NDCG: predicted top-k_ndcg key counts iff it appears in GT
    *top-k_ndcg*. Both rankings are graded by their position in their
    respective top-lists, so a predicted #1 that matches GT #50 still
    contributes 1 / log2(2) at rank 1 in DCG.
    """
    # Recall@k_recall: small bool matrix from k_recall slices on both sides.
    rec_actual = actual_keys[:, :k_recall]
    rec_expected = expected_keys[:, :k_recall]
    membership_recall = (rec_actual[:, :, None] == rec_expected[:, None, :]).any(axis=2)
    recall = float(membership_recall.sum(axis=1).mean()) / k_recall

    # NDCG@k_ndcg: bigger bool matrix from k_ndcg slices.
    ndcg_actual = actual_keys[:, :k_ndcg]
    ndcg_expected = expected_keys[:, :k_ndcg]
    membership_ndcg = (ndcg_actual[:, :, None] == ndcg_expected[:, None, :]).any(axis=2)
    discount = 1.0 / np.log2(np.arange(2, k_ndcg + 2))
    dcg = (membership_ndcg * discount).sum(axis=1)
    idcg = float(discount.sum())  # |GT| >= k_ndcg by construction
    ndcg = float((dcg / idcg).mean())
    return recall, ndcg


def search_top(
    index: On[DenseIndex],
    arena: Arena,
    vectors: np.ndarray,
    query_ids: np.ndarray,
    k: int,
    expansion: int,
) -> tuple[np.ndarray, float]:
    """Return timed numeric-key search results with each query's own key removed."""
    started = time.monotonic()
    matches = index.search(memoryview(vectors), k + 1, arena, expansion_factor=expansion)
    elapsed = time.monotonic() - started
    keys = np.asarray(matches.keys)[:, :, 8:].view(">u8")[..., 0]
    counts = np.asarray(matches.counts)
    actual = np.full((len(query_ids), k), -1, dtype=np.int64)
    for row, (values, count, query_id) in enumerate(zip(keys, counts, query_ids, strict=True)):
        values = values[:count]
        neighbors = values[values != query_id][:k]
        actual[row, : len(neighbors)] = neighbors
    return actual, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path.cwd(), help="embedding collection root")
    parser.add_argument("--model-subdir", required=True)
    parser.add_argument("--output-suffix", default="body", choices=["body", "title"])
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--num-queries", type=int, default=10000)
    parser.add_argument(
        "--k-recall",
        type=int,
        default=10,
        help="cutoff for Recall@k",
    )
    parser.add_argument(
        "--k-ndcg",
        type=int,
        default=100,
        help="cutoff for NDCG@k; also drives how many GT neighbors are loaded "
        "and how many results we ask the index for (k_ndcg + 1 to drop self)",
    )
    parser.add_argument(
        "--ef-search",
        default="16,32,64,128,256,512,1024",
        help="comma-separated efSearch values to sweep",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="USearch search threads, with 0 using the native default",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from usearch import Arena, DenseIndex, Executor

    model_root = args.output / args.model_subdir
    index_path = (
        args.index if args.index is not None else model_root / f"{args.output_suffix}.safegraphs"
    )
    if not index_path.is_file():
        raise SystemExit(f"index not found at {index_path}")

    print(f"loading index {index_path} ...", flush=True)
    started = time.monotonic()
    executor = Executor.for_ram(args.threads)
    index = DenseIndex.load_ram(index_path, executor=executor)
    bound = index.on(executor)
    arena = Arena(executor)
    print(
        f"  loaded {len(index):,} vectors in {time.monotonic() - started:.1f}s",
        flush=True,
    )

    print(f"discovering shards under {model_root} ...", flush=True)
    shards = discover_collection(model_root, args.output_suffix)
    total_vectors = sum(s.row_count for s in shards)
    if total_vectors != len(index):
        print(
            f"  WARN: index size {len(index):,} != collection size {total_vectors:,}",
            flush=True,
        )
    if not shards:
        parser.error(f"no embedding shards under {model_root}")
    first_blob = shards[0].path
    with first_blob.open("rb") as file:
        _, dimensions = struct.unpack("<II", file.read(8))
    if index.dimensions != dimensions:
        parser.error(f"index has {index.dimensions} dimensions, collection has {dimensions}")
    print(f"  {total_vectors:,} vectors x {dimensions}d", flush=True)

    rng = np.random.default_rng(args.seed)
    query_ids = np.sort(rng.choice(total_vectors, size=args.num_queries, replace=False)).astype(
        np.int64
    )
    print(f"sampled {args.num_queries:,} query IDs", flush=True)

    print("loading query vectors and exact ground truth ...", flush=True)
    started = time.monotonic()
    query_vectors = gather_query_vectors(shards, dimensions, query_ids)
    expected_keys = gather_ground_truth(
        model_root, args.output_suffix, shards, query_ids, max(args.k_recall, args.k_ndcg)
    )
    print(f"  loaded in {time.monotonic() - started:.1f}s", flush=True)

    ef_values = [int(x) for x in args.ef_search.split(",") if x.strip()]
    print(
        f"sweeping ef_search over {ef_values} (recall@{args.k_recall}, ndcg@{args.k_ndcg}) ...",
        flush=True,
    )
    print(
        f"{'ef_search':>10}  "
        f"{'recall@' + str(args.k_recall):>12}  {'recall q/s':>12}  "
        f"{'ndcg@' + str(args.k_ndcg):>12}  {'ndcg q/s':>12}"
    )

    # Two search calls per ef: one with count=k_recall+1 to get a meaningful
    # recall@k_recall curve at the requested ef, and one with count=k_ndcg+1
    # for NDCG. USearch coerces the internal expansion to >= count, so a
    # single shared count=k_ndcg+1 would flatten the recall@k_recall sweep
    # at low ef (effective ef becomes k_ndcg+1 regardless).
    expected_recall = expected_keys[:, : args.k_recall]
    expected_ndcg = expected_keys[:, : args.k_ndcg]
    discount = 1.0 / np.log2(np.arange(2, args.k_ndcg + 2))
    idcg = float(discount.sum())

    for ef in ef_values:
        actual_recall, elapsed_recall = search_top(
            bound, arena, query_vectors, query_ids, args.k_recall, ef
        )
        membership_recall = (actual_recall[:, :, None] == expected_recall[:, None, :]).any(axis=2)
        recall = float(membership_recall.sum(axis=1).mean()) / args.k_recall
        rate_recall = args.num_queries / max(elapsed_recall, 1e-3)
        actual_ndcg, elapsed_ndcg = search_top(
            bound, arena, query_vectors, query_ids, args.k_ndcg, ef
        )
        membership_ndcg = (actual_ndcg[:, :, None] == expected_ndcg[:, None, :]).any(axis=2)
        dcg = (membership_ndcg * discount).sum(axis=1)
        ndcg = float((dcg / idcg).mean())
        rate_ndcg = args.num_queries / max(elapsed_ndcg, 1e-3)
        print(
            f"{ef:>10}  "
            f"{recall * 100:>11.4f}%  {rate_recall:>12,.0f}  "
            f"{ndcg * 100:>11.4f}%  {rate_ndcg:>12,.0f}"
        )


if __name__ == "__main__":
    main()
