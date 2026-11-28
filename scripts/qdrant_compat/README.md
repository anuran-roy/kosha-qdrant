# Qdrant compatibility: differential filter tests

Each script loads the same points into Kosha's Qdrant-compatible API
(`crates/kosha-server/src/qdrant.rs`) and into `qdrant-client`'s local mode
(`QdrantClient(":memory:")`, the client's reference implementation of
Qdrant's filter semantics), then checks that every filter selects the same
points through `scroll`, `count` and filtered `query_points` (top-k order
included).

- `filters_random.py`: 400 random points, full-text (with a `text` index),
  geo radius / bounding box / polygon, `values_count`, `nested`, `is_null`,
  `min_should`, combinations, and delete by filter.
- `filters_edge.py`: the edge cases of Qdrant's semantics: bool / integer /
  float kept distinct by exact match, `except` on arrays and nulls,
  timezone-aware datetime ranges, strict paths (`items.sku` vs
  `items[].sku`), `[null]` vs `[]`, `has_id` inside `nested`, phrase /
  prefix / substring, geo boundaries.

```bash
pip install qdrant-client
cargo build -p kosha-server
KOSHA_API_KEY=sk-test KOSHA_ROLE=standalone target/debug/kosha-server &
python3 scripts/qdrant_compat/filters_random.py
python3 scripts/qdrant_compat/filters_edge.py
```

`KOSHA_URL` (default `http://localhost:8080`) and `KOSHA_API_KEY` (default
`sk-test`) point them elsewhere. Each exits non-zero on any mismatch.
