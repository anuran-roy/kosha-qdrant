# Qdrant compatibility

Kosha serves a subset of Qdrant's REST API, so you can point `qdrant-client`
or any Qdrant REST caller at a Kosha server. The server translates each
Qdrant request into the native `/v1` calls and dispatches those as usual, so
API keys, key scopes, billing and query-to-ingest forwarding apply unchanged.
The code is [`crates/kosha-server/src/qdrant.rs`](../../crates/kosha-server/src/qdrant.rs)
and [`qdrant_filter.rs`](../../crates/kosha-server/src/qdrant_filter.rs).

```python
from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://localhost:8080", api_key="sk-kosha-dev")
client.create_collection("docs", vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
client.upsert("docs", points=[models.PointStruct(id=1, vector=[...], payload={"city": "Berlin"})])
client.query_points("docs", query=[...], limit=10,
                    query_filter=models.Filter(must=[models.FieldCondition(key="city", match=models.MatchValue(value="Berlin"))]))
```

Send the key as Qdrant does (`api-key: <key>`), or as Kosha does
(`Authorization: Bearer <key>`, `X-Api-Key`). `GET /` answers like a Qdrant
server, without a key, and reports version `1.12.0`. Pass
`check_compatibility=False` to the client to skip its version check.

## Routes

| Route | What Kosha does |
| --- | --- |
| `GET /collections` | Lists your namespaces. |
| `PUT /collections/{c}` | Creates a namespace. Takes one unnamed vector (`{"size", "distance"}`) or named vectors (`{"name": {"size", "distance"}}`). |
| `GET /collections/{c}`, `GET /collections/{c}/exists` | Collection info (vector config, point count, payload indexes), existence. |
| `DELETE /collections/{c}` | Deletes the namespace. |
| `PUT /collections/{c}/points` | Upsert, as a `points` list or a `batch`. Upserting an existing id replaces the whole point. |
| `POST /collections/{c}/points`, `GET /collections/{c}/points/{id}` | Retrieve by id, with `with_payload` (bool, key list, `include` / `exclude`) and `with_vector` (bool or names). |
| `POST /collections/{c}/points/delete` | Delete by ids or by filter. |
| `POST /collections/{c}/points/query` | Nearest vector (`query` as a vector or `{"nearest": ...}`), search by a point's own vector (`query` as an id), or a filter-only listing with no `query`. Takes `using`, `filter`, `limit`, `offset`, `score_threshold`. |
| `POST /collections/{c}/points/search` | The older search call, same options. |
| `POST /collections/{c}/points/scroll` | Pages in id order; `next_page_offset` is the first id of the next page. |
| `POST /collections/{c}/points/count` | Exact count, with an optional filter. |
| `PUT /collections/{c}/index`, `DELETE /collections/{c}/index/{field}` | Records a payload index in the collection config. Kosha indexes every payload key at upsert, so only a `text` index changes behavior: its tokenizer settings decide how `match.text` matches that key. |

Scores are cosine similarity, as Qdrant reports them for `Cosine`. (Kosha's
native kNN score is `(cosine + 1) * 10`; the adapter converts it back.)

## Filters

The adapter accepts every Qdrant filter condition except `has_vector` and
`slice`:

- `must`, `should`, `must_not`, `min_should`, and filters nested inside conditions;
- `match` with `value`, `any`, `except`, `text`, `text_any`, `phrase`, `prefix`, `substring`;
- `range` over numbers, and over datetimes (`DatetimeRange`, with time zones);
- `geo_radius`, `geo_bounding_box` (including boxes across the antimeridian), `geo_polygon` with holes;
- `values_count`, `is_empty`, `is_null`, `has_id`, and `nested` (all conditions on one array element);
- keys with nested objects (`meta.k`), arrays of objects (`items[].sku`) and array indexes (`items[0].sku`).

They follow Qdrant's semantics. Exact match keeps booleans, integers and
floats apart (`7` does not match `7.0`). `items.sku` does not reach into an
array; `items[].sku` does. `except` matches a point with any non-null value
outside the list. `[null]` counts as null and not as empty.

The adapter answers each filter in two steps. Kosha first narrows the
candidates with a native clause: an exact one where Kosha can express the
condition (keyword, number and bool matches, number ranges, `has_id`,
`is_empty`, `is_null`), or a wider one where it cannot (a circle around a
geo shape, the query's words for full-text, each `nested` condition on its
own). The adapter then checks every candidate's stored payload against the
original filter with a port of the reference evaluator that ships in
`qdrant-client`'s local mode.

[`scripts/qdrant_compat`](../../scripts/qdrant_compat/README.md) holds two
tests that run the same points and filters through Kosha and through that
reference, and compare `scroll`, `count` and filtered `query_points` results
(top-k order included). Run them after you change the adapter.

### How the adapter indexes payloads

Each payload value becomes a Kosha field named by its path, one name per
value type: `city` (Keyword), `n~num` (Float), `ok~bool` (Boolean), `loc~geo`
(GeoPoint), and `city~tok` (Keyword, one value per lowercased word). Two
marker fields, `~has` and `~null`, list the paths that hold a non-empty value
and a null. The adapter's own fields (`~id`, `~payload`, `~vec`, `~meta`)
start with `~`, which no payload key can produce, because the indexer skips
keys that contain `~`.

The adapter stores the payload JSON as you sent it and returns it unchanged.

## Cost

A filter Kosha can express in full costs one native search. Any other
filter costs more:

- `query_points` asks for 4× the requested hits (at least 64), and widens
  by 4× again, up to 10,000 candidates, until enough pass the check.
- `count`, `scroll` and delete by filter page through every candidate the
  native clause selects, 1,000 at a time.

Release build, 20,000 points with 64-dimension vectors, one run on a
4-CPU container:

| Filter | Top-10 `query_points` | `count` |
| --- | ---: | ---: |
| None | 3 ms | 21 ms |
| `n < 100` (exact) | 2 ms | 3 ms |
| Geo radius, 1,000 km | 8 ms | 19 ms |
| Full-text, two words | 4 ms | 53 ms |
| `nested`, two conditions | 5 ms | 68 ms |

## Not supported

- **Distances other than `Cosine`.** Creating a collection with `Dot`,
  `Euclid` or `Manhattan` returns 400. With normalized embeddings, Cosine
  ranks the same as Dot.
- **gRPC.** Use the REST client (`prefer_grpc=False`, the default).
- **Payload-only updates**: `set_payload`, `overwrite_payload`,
  `delete_payload`, `clear_payload`. Upsert the whole point instead.
- **Other query kinds**: `prefetch`, fusion, recommend, discover, context,
  order-by, sample, and grouping. Sparse and multi-vectors.
- **Snapshots, aliases, shard and cluster APIs, collection updates.**
- **Text indexes Kosha cannot reproduce.** The `multilingual` tokenizer,
  `stopwords`, `stemmer` and `ascii_folding` return 400 at index creation.
  `word`, `whitespace` and `prefix` work, with `lowercase`,
  `min_token_len` and `max_token_len`.
- **Quoted keys**, and payload keys containing `.`, `[`, `]` or `~`.
  Filters on quoted keys return 400; the indexer skips the others.
- **Id order in scroll.** Kosha sorts ids as strings, so `10` comes
  before `2`. Pagination still visits each point once.
- **Persistence in standalone mode.** `KOSHA_ROLE=standalone` keeps the
  catalog in memory, so collections disappear when the process stops. Use
  the Postgres and S3 setup from [docs/development.md](../development.md)
  to keep them.

A route outside the table returns 404 with
`{"status": {"error": "..."}}`, the shape Qdrant uses for errors.
