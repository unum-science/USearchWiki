"""Keys and day counts as the published shards encode them, and one local collection read back."""

import datetime
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from usearchwiki import WikiDataset, WikiKey, civil_from_days

EXAMPLE = Path(os.environ.get("USEARCHWIKI_EXAMPLE", Path(__file__).parents[1] / "data/example"))


def test_key_round_trip_keeps_uuid_version_and_variant():
    key = WikiKey(collection=74, page=9646932, revision=1295127271, section=3)
    raw = key.encode()
    assert raw[6] >> 4 == 8 and raw[8] >> 6 == 2
    assert WikiKey.decode(raw) == key
    assert WikiKey.decode(raw).article == WikiKey(74, 9646932, 1295127271)


def test_entity_keys_carry_the_qid():
    assert WikiKey(0xFFFF, 90, 0).qid == 90
    assert WikiKey(74, 90, 1).qid is None


def test_days_match_the_calendar_and_reach_before_year_one():
    for date in [
        datetime.date(1970, 1, 1),
        datetime.date(1789, 7, 14),
        datetime.date(1, 1, 1),
        datetime.date(2026, 11, 3),
    ]:
        days = (date - datetime.date(1970, 1, 1)).days
        assert civil_from_days(days) == (date.year, date.month, date.day)
    assert civil_from_days((datetime.date(1, 1, 1) - datetime.date(1970, 1, 1)).days - 1) == (
        0,
        12,
        31,
    )


@pytest.mark.skipif(
    not (EXAMPLE.parent / "collections.parquet").exists(), reason="no local example collection"
)
def test_example_sections_tile_the_text_and_carry_one_gte_vector_each():
    dataset = WikiDataset.open(EXAMPLE)
    for row in [0, 4095, 4096, len(dataset) - 1]:
        document = dataset.document(row)
        assert dataset.collections[document.key.collection] == document.collection
        assert "".join(section.text for section in document.sections) == document.text
        assert len(dataset.vectors("gte", row, 1)) == len(document.sections)
    assert dataset.vectors("qwen", 4095, 2).shape == (2, 1024)
    assert dataset.find(document.key).row == len(dataset) - 1


def test_projected_lookup_and_rows_cover_uneven_and_missing_shards(tmp_path):
    parquet = tmp_path / "parquet"
    parquet.mkdir()
    keys = [WikiKey(0, row, 1) for row in range(11)]

    def table(first, end):
        return pa.table(
            {
                "key": pa.array([key.encode() for key in keys[first:end]], type=pa.binary(16)),
                "title": [f"Document {row}" for row in range(first, end)],
            }
        )

    with pq.ParquetWriter(parquet / "0-8.parquet", table(0, 1).schema) as writer:
        writer.write_table(table(0, 2))
        writer.write_table(table(2, 7))
        writer.write_table(table(7, 8))
    pq.write_table(table(9, 11), parquet / "9-11.parquet")

    dataset = WikiDataset(tmp_path, [])
    assert dataset._rows(".parquet", 4, 4, ["title"])["title"].to_pylist() == [
        "Document 4",
        "Document 5",
        "Document 6",
        "Document 7",
    ]
    assert dataset.lookup(
        [keys[7], WikiKey(0, 9, 1, section=2).encode(), keys[8]], columns=["title"]
    ) == {
        keys[7]: (7, {"title": "Document 7"}),
        keys[9]: (9, {"title": "Document 9"}),
    }
    with pytest.raises(IndexError, match="row 8"):
        dataset._rows(".parquet", 7, 2, ["title"])


def test_native_batches_preserve_query_order_and_release_arena(tmp_path):
    usearch = pytest.importorskip("usearch")
    dataset = WikiDataset(tmp_path, [])
    first, second = WikiKey(0, 1, 1), WikiKey(0, 2, 1)
    keys = np.frombuffer(first.encode() + second.encode() + first.encode(), dtype=np.uint8)
    for dimensions, graph_name in [
        (1024, "index-qwen-documents"),
        (128, "index-gte-sections"),
    ]:
        rows = np.eye(3, dimensions, dtype=np.float16)
        index = usearch.DenseIndex.init_ram(
            dimensions, usearch.DenseMetric.INNER, usearch.Scalar.F16
        )
        index.insert(memoryview(keys.reshape(3, 16)), memoryview(rows))
        index.save(tmp_path / f"{graph_name}.safegraphs")

    _, executor = dataset.graph("qwen")
    arena = usearch.Arena(executor)
    queries = np.eye(2, 1024, dtype=np.float16)
    dense = dataset.search_batch("qwen", queries, 1, arena=arena)
    assert dense == [[(first, 0.0)], [(second, 0.0)]]
    assert dataset.graph("gte")[1] is executor
    queries = np.eye(3, 128, dtype=np.float16)
    section_queries = [queries[1:2], queries[::2], queries[:0], queries[:1]]
    assert dataset.search_batch("gte", section_queries, 1, arena=arena) == [
        [(second, 1.0)],
        [(first, 2.0)],
        [],
        [(first, 1.0)],
    ]
    assert dense == [[(first, 0.0)], [(second, 0.0)]]
