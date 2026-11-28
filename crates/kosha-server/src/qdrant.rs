//! Qdrant-compatible REST API: a thin translation layer.
//!
//! Requests on `/collections...` (and `GET /`) are rewritten into the
//! ordinary `/v1/namespaces/...` calls and re-dispatched, so API keys,
//! scopes, billing and query/ingest forwarding apply unchanged. A
//! collection is a namespace; a point is a document:
//!
//! - `~id`      Keyword, the point id (has_id, retrieve, delete);
//! - `~payload` stored-only Text, the payload JSON, returned verbatim;
//! - `~vec`     Vector, the unnamed vector; `~vec_{name}` per named vector;
//! - each payload value as a typed field named by its path, for filters
//!   (see `qdrant_filter.rs`: Kosha narrows the candidates, and each one
//!   is then checked against its stored payload with Qdrant's semantics).
//!
//! The collection config (vector sizes, distances, payload indexes) lives
//! in one document, [`META_ID`], excluded from scroll/count. Only `Cosine`
//! distance is served: that is the only metric Kosha's kNN scores with.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::http::{Request, Response};

#[path = "qdrant_filter.rs"]
mod filter;

const META_ID: &str = "__qdrant_collection_config__";
// `~` never starts a field the payload indexer writes.
const ID_FIELD: &str = "~id";
const PAYLOAD_FIELD: &str = "~payload";
const META_FIELD: &str = "~meta";
const VEC_FIELD: &str = "~vec";
const VERSION: &str = "1.12.0";
/// Page size when the adapter scans candidates itself.
const SCAN_BATCH: usize = 1000;
/// The deepest kNN a residual filter widens to.
const MAX_KNN_K: usize = 10_000;

type Dispatch<'a> = &'a dyn Fn(Request) -> Response;

/// `Some(response)` for a Qdrant route, `None` for every other request.
pub(crate) fn handle(request: &Request, dispatch: Dispatch) -> Option<Response> {
    let path = request.target.split('?').next().unwrap_or("");
    if request.method == "GET" && path == "/" {
        return Some(ok(
            json!({"title": "qdrant - vector search engine (kosha)", "version": VERSION}),
            false,
        ));
    }
    let rest = path.strip_prefix("/collections")?;
    if !(rest.is_empty() || rest.starts_with('/')) {
        return None;
    }
    let parts: Vec<String> = rest
        .split('/')
        .filter(|s| !s.is_empty())
        .map(crate::path_decode)
        .collect();
    let body: Value = if request.body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&request.body) {
            Ok(v) => v,
            Err(e) => return Some(err(400, &format!("invalid JSON: {e}"))),
        }
    };
    let api = Api { request, dispatch };
    let p: Vec<&str> = parts.iter().map(String::as_str).collect();
    let result = match (request.method.as_str(), p.as_slice()) {
        ("GET", []) => api.list_collections(),
        ("GET", [c]) => api.get_collection(c),
        ("GET", [c, "exists"]) => api.collection_exists(c),
        ("PUT", [c]) => api.create_collection(c, &body),
        ("DELETE", [c]) => api
            .call("DELETE", &format!("/v1/namespaces/{}", enc(c)), None)
            .map(|_| json!(true)),
        ("PUT", [c, "index"]) | ("POST", [c, "index"]) => api.create_index(c, &body),
        ("DELETE", [c, "index", field]) => api.delete_index(c, field),
        ("PUT", [c, "points"]) => api.upsert(c, &body),
        ("POST", [c, "points"]) => api.retrieve(c, &body),
        ("GET", [c, "points", id]) => api
            .retrieve(
                c,
                &json!({"ids": [id], "with_payload": true, "with_vector": true}),
            )
            .and_then(|v| {
                v.as_array()
                    .and_then(|a| a.first().cloned())
                    .ok_or((404, format!("point {id} not found")))
            }),
        ("POST", [c, "points", "delete"]) => api.delete(c, &body),
        ("POST", [c, "points", "search"]) => api.search(c, &body),
        ("POST", [c, "points", "query"]) => api.query(c, &body),
        ("POST", [c, "points", "scroll"]) => api.scroll(c, &body),
        ("POST", [c, "points", "count"]) => api.count(c, &body),
        _ => Err((
            404,
            format!(
                "{} {path} is not supported by the Qdrant compatibility API",
                request.method
            ),
        )),
    };
    Some(match result {
        Ok(v) => ok(v, true),
        Err((status, message)) => err(status, &message),
    })
}

struct Api<'a> {
    request: &'a Request,
    dispatch: Dispatch<'a>,
}

type Res = Result<Value, (u16, String)>;

impl Api<'_> {
    /// One Kosha call with the caller's own headers (and so credential).
    fn call(&self, method: &str, target: &str, body: Option<Value>) -> Res {
        let mut headers: HashMap<String, String> = self.request.headers.clone();
        headers.insert("content-type".into(), "application/json".into());
        let mut response = (self.dispatch)(Request {
            method: method.into(),
            target: target.into(),
            headers,
            body: body.map(|b| b.to_string().into_bytes()).unwrap_or_default(),
        });
        let status = response.status();
        let value: Value = serde_json::from_slice(&response.body_bytes()).unwrap_or(Value::Null);
        if status >= 400 {
            let message = value
                .pointer("/error/message")
                .or_else(|| value.get("message"))
                .or_else(|| value.get("error"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| value.to_string());
            return Err((status, message));
        }
        Ok(value)
    }

    fn ns(&self, collection: &str, action: &str, body: Value) -> Res {
        self.call(
            "POST",
            &format!("/v1/namespaces/{}/{action}", enc(collection)),
            Some(body),
        )
    }

    fn list_collections(&self) -> Res {
        let v = self.call("GET", "/v1/namespaces", None)?;
        let names: Vec<Value> = v["namespaces"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|n| n.get("name").or(Some(n)).and_then(Value::as_str))
            .map(|n| json!({"name": n}))
            .collect();
        Ok(json!({"collections": names}))
    }

    /// The stored collection config, or 404.
    fn config(&self, c: &str) -> Res {
        let lookup =
            json!({"query_text": "", "filter": id_terms(&[json!(META_ID)]), "max_results": 1});
        let hits = self.ns(c, "search", lookup)?;
        let field = hits["results"]
            .as_array()
            .and_then(|r| r.first())
            .and_then(|d| field_value(d, META_FIELD))
            .ok_or((404, format!("Collection `{c}` doesn't exist!")))?;
        serde_json::from_str(&field).map_err(|e| (500, e.to_string()))
    }

    fn collection_exists(&self, c: &str) -> Res {
        match self.config(c) {
            Ok(_) => Ok(json!({"exists": true})),
            Err((404, _)) => Ok(json!({"exists": false})),
            Err(e) => Err(e),
        }
    }

    fn put_config(&self, c: &str, config: &Value) -> Res {
        let doc = json!({"id": META_ID, "fields": [
            {"name": ID_FIELD, "field_type": "Keyword", "value": META_ID},
            {"name": META_FIELD, "field_type": "Text", "value": config.to_string()},
        ]});
        self.ns(c, "documents", json!({"documents": [doc]}))
    }

    /// Payload indexes are recorded, not built: every payload key is
    /// indexed already. A `text` index changes how `match.text` matches.
    fn create_index(&self, c: &str, body: &Value) -> Res {
        let field = body["field_name"]
            .as_str()
            .ok_or((400, "missing field_name".to_string()))?;
        let schema = body
            .get("field_schema")
            .cloned()
            .unwrap_or(json!("keyword"));
        filter::check_index_schema(&schema)?;
        let mut config = self.config(c)?;
        config["payload_schema"][field] = schema;
        self.put_config(c, &config)?;
        Ok(completed())
    }

    fn delete_index(&self, c: &str, field: &str) -> Res {
        let mut config = self.config(c)?;
        if let Some(schema) = config["payload_schema"].as_object_mut() {
            schema.remove(field);
        }
        self.put_config(c, &config)?;
        Ok(completed())
    }

    fn get_collection(&self, c: &str) -> Res {
        let config = self.config(c)?;
        let count = self.count(c, &json!({}))?["count"].clone();
        Ok(json!({
            "status": "green",
            "optimizer_status": "ok",
            "points_count": count,
            "indexed_vectors_count": count,
            "segments_count": 1,
            "payload_schema": payload_schema(&config["payload_schema"]),
            "config": {
                "params": {"vectors": config["vectors"], "shard_number": 1, "replication_factor": 1,
                           "write_consistency_factor": 1, "on_disk_payload": true},
                "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000},
                "optimizer_config": {"deleted_threshold": 0.2, "vacuum_min_vector_number": 1000,
                    "default_segment_number": 0, "flush_interval_sec": 5},
                "wal_config": {"wal_capacity_mb": 32, "wal_segments_ahead": 0},
            },
        }))
    }

    fn create_collection(&self, c: &str, body: &Value) -> Res {
        let vectors = body.get("vectors").cloned().unwrap_or(json!({}));
        // Unnamed (`{size, distance}`) or named (`{name: {size, distance}}`).
        let named: Vec<(String, &Value)> = if vectors.get("size").is_some() {
            vec![(String::new(), &vectors)]
        } else {
            vectors
                .as_object()
                .into_iter()
                .flatten()
                .map(|(k, v)| (k.clone(), v))
                .collect()
        };
        for (name, params) in &named {
            let distance = params["distance"].as_str().unwrap_or("Cosine");
            if distance != "Cosine" {
                return Err((400, format!("vector `{name}`: distance {distance} is not supported; Kosha serves Cosine only")));
            }
        }
        let mut fields = Map::new();
        fields.insert(ID_FIELD.into(), json!({"type": "KEYWORD"}));
        fields.insert(
            PAYLOAD_FIELD.into(),
            json!({"type": "TEXT", "indexed": false, "stored": true}),
        );
        fields.insert(
            META_FIELD.into(),
            json!({"type": "TEXT", "indexed": false, "stored": true}),
        );
        for (name, _) in &named {
            fields.insert(vec_field(name), json!({"type": "VECTOR"}));
        }
        self.call(
            "POST",
            "/v1/namespaces",
            Some(json!({"namespace": c, "schema": {"fields": fields}})),
        )?;
        self.put_config(c, &json!({"vectors": vectors, "payload_schema": {}}))?;
        Ok(json!(true))
    }

    fn upsert(&self, c: &str, body: &Value) -> Res {
        let mut points: Vec<Value> = body["points"].as_array().cloned().unwrap_or_default();
        if let Some(batch) = body.get("batch") {
            let ids = batch["ids"].as_array().cloned().unwrap_or_default();
            for (i, id) in ids.into_iter().enumerate() {
                let vector = match &batch["vectors"] {
                    Value::Array(a) => a.get(i).cloned().unwrap_or(Value::Null),
                    Value::Object(o) => {
                        Value::Object(o.iter().map(|(k, v)| (k.clone(), v[i].clone())).collect())
                    }
                    _ => Value::Null,
                };
                points.push(json!({"id": id, "vector": vector, "payload": batch["payloads"][i]}));
            }
        }
        let mut documents = Vec::with_capacity(points.len());
        for point in &points {
            let id = id_string(&point["id"]).ok_or((
                400,
                "point id must be an unsigned integer or UUID".to_string(),
            ))?;
            let payload = match &point["payload"] {
                Value::Null => json!({}),
                p => p.clone(),
            };
            let mut fields = vec![
                json!({"name": ID_FIELD, "field_type": "Keyword", "value": id}),
                json!({"name": PAYLOAD_FIELD, "field_type": "Text", "value": payload.to_string()}),
            ];
            match &point["vector"] {
                Value::Array(_) => fields.push(vector_field("", &point["vector"])),
                Value::Object(o) => fields.extend(o.iter().map(|(k, v)| vector_field(k, v))),
                _ => {}
            }
            fields.extend(filter::index_fields(&payload));
            documents.push(json!({"id": id, "fields": fields}));
        }
        self.ns(c, "documents", json!({"documents": documents}))?;
        Ok(completed())
    }

    fn retrieve(&self, c: &str, body: &Value) -> Res {
        let ids = body["ids"].as_array().cloned().unwrap_or_default();
        if ids.is_empty() {
            return Ok(json!([]));
        }
        let hits = self.ns(c, "search", search_body(id_terms(&ids), ids.len(), false))?;
        Ok(json!(points(results(&hits), body, false)))
    }

    fn delete(&self, c: &str, body: &Value) -> Res {
        let native = match (body.get("points"), body.get("filter")) {
            (Some(ids), _) => id_terms(ids.as_array().map(Vec::as_slice).unwrap_or(&[])),
            (None, Some(f)) => {
                let plan = self.plan(c, Some(f))?;
                if plan.exact {
                    plan.native
                } else {
                    // Delete exactly the points that pass, by id.
                    let ids: Vec<Value> = self
                        .scan(c, &plan, None, usize::MAX)?
                        .iter()
                        .map(|d| json!(hit_id(d)))
                        .collect();
                    for chunk in ids.chunks(SCAN_BATCH) {
                        self.ns(c, "delete", json!({"filter": id_terms(chunk)}))?;
                    }
                    return Ok(completed());
                }
            }
            _ => return Err((400, "delete needs `points` or `filter`".into())),
        };
        self.ns(c, "delete", json!({"filter": native}))?;
        Ok(completed())
    }

    /// `POST /points/search`: `vector` is an array or `{name, vector}`.
    fn search(&self, c: &str, body: &Value) -> Res {
        let (name, vector) = match &body["vector"] {
            Value::Object(o) => (
                o.get("name").and_then(Value::as_str).unwrap_or(""),
                o.get("vector").cloned().unwrap_or_default(),
            ),
            v => ("", v.clone()),
        };
        self.knn(c, body, name, vector)
    }

    /// `POST /points/query`: nearest-vector queries (`query` an array,
    /// `{"nearest": [...]}`, or a point id to search by its vector), or a
    /// filter-only scroll when `query` is absent.
    fn query(&self, c: &str, body: &Value) -> Res {
        let using = body["using"].as_str().unwrap_or("");
        let mut query = body.get("query").cloned().unwrap_or(Value::Null);
        if let Some(n) = query.get("nearest") {
            query = n.clone();
        }
        let points = match query {
            Value::Null => {
                // `query`'s offset is a count, not a scroll id.
                let mut scroll = body.clone();
                scroll["offset"] = Value::Null;
                self.scroll(c, &scroll)?["points"].clone()
            }
            Value::Array(_) => self.knn(c, body, using, query)?,
            id @ (Value::Number(_) | Value::String(_)) => {
                let point = self.retrieve(c, &json!({"ids": [id], "with_vector": [using]}))?;
                let vector = point[0]["vector"].clone();
                let vector = if using.is_empty() {
                    vector
                } else {
                    vector[using].clone()
                };
                if vector.is_null() {
                    return Err((404, format!("point {id} has no vector `{using}`")));
                }
                let mut v = self.knn(c, body, using, vector)?;
                let id = id_string(&id);
                v.as_array_mut()
                    .unwrap()
                    .retain(|p| id_string(&p["id"]) != id);
                v
            }
            _ => {
                return Err((
                    400,
                    "unsupported `query`: only nearest-vector and point-id queries are served"
                        .into(),
                ))
            }
        };
        Ok(json!({"points": points}))
    }

    fn knn(&self, c: &str, body: &Value, name: &str, vector: Value) -> Res {
        let limit = body["limit"].as_u64().unwrap_or(10) as usize;
        let offset = body["offset"].as_u64().unwrap_or(0) as usize;
        let want = limit + offset;
        let plan = self.plan(c, body.get("filter"))?;
        // Exact filter: one kNN. Residual filter: widen k until enough
        // candidates pass, or the filter's matches run out.
        let mut k = if plan.exact { want } else { (want * 4).max(64) };
        let passed = loop {
            let knn = json!({"field": vec_field(name), "vector": vector, "k": k,
                             "num_candidates": (k * 10).max(100), "filter": plan.native});
            let hits = self.ns(
                c,
                "search",
                json!({"query_text": "", "knn": knn, "max_results": k}),
            )?;
            let found = results(&hits);
            let exhausted = found.len() < k || k >= MAX_KNN_K;
            let passed: Vec<Value> = found.iter().filter(|d| passes(&plan, d)).cloned().collect();
            if passed.len() >= want || exhausted {
                break passed;
            }
            k = (k * 4).min(MAX_KNN_K);
        };
        let page: Vec<Value> = passed.into_iter().skip(offset).take(limit).collect();
        let mut out = points(&page, body, true);
        if let Some(threshold) = body["score_threshold"].as_f64() {
            out.retain(|p| p["score"].as_f64().unwrap_or(0.0) >= threshold);
        }
        Ok(json!(out))
    }

    /// Ordered by id (as a string). `next_page_offset` is the first id of
    /// the next page, which a later call's `offset` starts at, inclusive.
    fn scroll(&self, c: &str, body: &Value) -> Res {
        let limit = body["limit"].as_u64().unwrap_or(10) as usize;
        let plan = self.plan(c, body.get("filter"))?;
        let offset = body.get("offset").and_then(id_string);
        let mut page = self.scan(c, &plan, offset.as_deref(), limit + 1)?;
        let next = if page.len() > limit {
            page.pop().map(|d| id_json(&hit_id(&d)))
        } else {
            None
        };
        Ok(json!({"points": points(&page, body, false), "next_page_offset": next}))
    }

    fn count(&self, c: &str, body: &Value) -> Res {
        let plan = self.plan(c, body.get("filter"))?;
        if !plan.exact {
            let n = self.scan(c, &plan, None, usize::MAX)?.len();
            return Ok(json!({"count": n}));
        }
        let mut search = search_body(plan.native, 1, false);
        search["exact_total_hits"] = json!(true);
        let hits = self.ns(c, "search", search)?;
        Ok(json!({"count": hits["total_hits"].as_u64().unwrap_or(0)}))
    }

    /// Plan a filter, with the payload schema when it has a full-text
    /// condition (a `text` index sets the tokenizer).
    fn plan(&self, c: &str, f: Option<&Value>) -> Result<filter::Plan, (u16, String)> {
        let text = f.is_some_and(|f| {
            let f = f.to_string();
            ["\"text\"", "\"text_any\"", "\"phrase\""]
                .iter()
                .any(|k| f.contains(k))
        });
        let schema = if text {
            self.config(c)?["payload_schema"].clone()
        } else {
            Value::Null
        };
        filter::plan(f, &schema)
    }

    /// Up to `limit` hits passing `plan`, in id order, starting at the
    /// point `from` (inclusive).
    fn scan(
        &self,
        c: &str,
        plan: &filter::Plan,
        from: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Value>, (u16, String)> {
        let mut out = Vec::new();
        if let Some(from) = from {
            // `search_after` is exclusive: the offset point itself first.
            let first = json!({"bool": {"must": [plan.native, id_terms(&[json!(from)])]}});
            let hits = self.ns(c, "search", search_body(first, 1, true))?;
            out.extend(results(&hits).iter().filter(|d| passes(plan, d)).cloned());
        }
        let mut after = from.map(str::to_string);
        while out.len() < limit {
            let batch = if plan.exact {
                (limit - out.len()).min(SCAN_BATCH)
            } else {
                SCAN_BATCH
            };
            let mut search = search_body(plan.native.clone(), batch, true);
            if let Some(a) = &after {
                search["search_after"] = json!([a]);
            }
            let hits = self.ns(c, "search", search)?;
            let found = results(&hits);
            let Some(last) = found.last() else { break };
            after = Some(hit_doc_id(last));
            out.extend(found.iter().filter(|d| passes(plan, d)).cloned());
            if found.len() < batch {
                break;
            }
        }
        out.truncate(limit);
        Ok(out)
    }
}

fn results(hits: &Value) -> &[Value] {
    hits["results"].as_array().map(Vec::as_slice).unwrap_or(&[])
}

/// Whether a hit passes the plan's filter, checked against its payload.
fn passes(plan: &filter::Plan, d: &Value) -> bool {
    match &plan.filter {
        None => true,
        Some(f) => filter::matches(f, &hit_payload(d), Some(&hit_id(d)), &plan.schema),
    }
}

fn hit_doc_id(d: &Value) -> String {
    d["doc_id"].as_str().unwrap_or_default().to_string()
}

fn hit_id(d: &Value) -> String {
    field_value(d, ID_FIELD).unwrap_or_else(|| hit_doc_id(d))
}

fn hit_payload(d: &Value) -> Value {
    field_value(d, PAYLOAD_FIELD)
        .and_then(|p| serde_json::from_str(&p).ok())
        .unwrap_or(json!({}))
}

/// `payload_schema` as `CollectionInfo` reports it.
fn payload_schema(schema: &Value) -> Value {
    let info = schema.as_object().into_iter().flatten().map(|(k, s)| {
        let data_type = s
            .get("type")
            .or(Some(s))
            .and_then(Value::as_str)
            .unwrap_or("keyword");
        let mut v = json!({"data_type": data_type, "points": 0});
        if s.is_object() {
            v["params"] = s.clone();
        }
        (k.clone(), v)
    });
    Value::Object(info.collect())
}

/// A filter-only search that never matches the config document.
fn search_body(filter: Value, max_results: usize, by_id: bool) -> Value {
    let filter = json!({"bool": {"must": [filter], "must_not": [{"term": {ID_FIELD: META_ID}}]}});
    let mut body = json!({"query_text": "", "filter": filter, "max_results": max_results});
    if by_id {
        body["sort"] = json!([{"_id": {"order": "asc"}}]);
    }
    body
}

fn id_terms(ids: &[Value]) -> Value {
    let ids: Vec<String> = ids.iter().filter_map(id_string).collect();
    json!({"terms": {ID_FIELD: ids}})
}

/// Kosha hits → Qdrant points (`ScoredPoint` when `scored`, else `Record`).
fn points(hits: &[Value], body: &Value, scored: bool) -> Vec<Value> {
    let with_payload = body
        .get("with_payload")
        .cloned()
        .unwrap_or(json!(scored || body.get("ids").is_some()));
    let with_vector = body
        .get("with_vector")
        .or_else(|| body.get("with_vectors"))
        .cloned()
        .unwrap_or(json!(false));
    hits.iter()
        .filter(|d| d["doc_id"] != META_ID)
        .map(|d| {
            let payload = select_payload(hit_payload(d), &with_payload);
            let mut p = json!({"id": id_json(&hit_id(d)), "payload": payload, "vector": select_vectors(d, &with_vector)});
            if scored {
                // Kosha's kNN score is `(cosine + 1) * 10`; Qdrant's is the cosine.
                p["score"] = json!(d["score"].as_f64().map_or(0.0, |s| s / 10.0 - 1.0));
                p["version"] = json!(0);
            }
            p
        })
        .collect()
}

fn select_payload(payload: Value, with: &Value) -> Value {
    let keep = |keys: &Value, include: bool| -> Value {
        let keys: Vec<&str> = keys
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        Value::Object(
            payload
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(k, _)| keys.contains(&k.as_str()) == include)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        )
    };
    match with {
        Value::Bool(true) => payload.clone(),
        Value::Array(_) => keep(with, true),
        Value::Object(o) if o.contains_key("include") => keep(&o["include"], true),
        Value::Object(o) if o.contains_key("exclude") => keep(&o["exclude"], false),
        _ => Value::Null,
    }
}

fn select_vectors(d: &Value, with: &Value) -> Value {
    let wanted = |name: &str| match with {
        Value::Bool(b) => *b,
        Value::Array(a) => a.iter().any(|n| n.as_str() == Some(name)),
        _ => false,
    };
    let mut named = Map::new();
    let mut unnamed = Value::Null;
    for f in d["fields"].as_array().into_iter().flatten() {
        let Some(field) = f["name"].as_str() else {
            continue;
        };
        let Some(name) = field.strip_prefix(VEC_FIELD) else {
            continue;
        };
        let name = name.strip_prefix('_').unwrap_or(name);
        if !wanted(name) {
            continue;
        }
        let v = match &f["value"] {
            Value::String(s) => serde_json::from_str(s).unwrap_or(Value::Null),
            v => v.clone(),
        };
        if name.is_empty() {
            unnamed = v
        } else {
            named.insert(name.into(), v);
        }
    }
    if !unnamed.is_null() {
        unnamed
    } else if named.is_empty() {
        Value::Null
    } else {
        Value::Object(named)
    }
}

fn field_value(doc: &Value, name: &str) -> Option<String> {
    doc["fields"]
        .as_array()?
        .iter()
        .find(|f| f["name"] == name)
        .map(|f| match &f["value"] {
            Value::String(s) => s.clone(),
            v => v.to_string(),
        })
}

fn vec_field(name: &str) -> String {
    if name.is_empty() {
        VEC_FIELD.into()
    } else {
        format!("{VEC_FIELD}_{name}")
    }
}

fn vector_field(name: &str, v: &Value) -> Value {
    json!({"name": vec_field(name), "field_type": "Vector", "value": v.to_string()})
}

fn id_string(id: &Value) -> Option<String> {
    match id {
        Value::Number(n) => n.as_u64().map(|n| n.to_string()),
        Value::String(s) if !s.is_empty() => Some(normalize_uuid(s).unwrap_or_else(|| s.clone())),
        _ => None,
    }
}

/// A UUID in Qdrant's canonical form: lowercase, hyphenated.
fn normalize_uuid(s: &str) -> Option<String> {
    let s = s.strip_prefix("urn:uuid:").unwrap_or(s);
    let s = s.trim_start_matches('{').trim_end_matches('}');
    let hex: String = s.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let h = hex.to_ascii_lowercase();
    Some(format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    ))
}

fn id_json(id: &str) -> Value {
    id.parse::<u64>()
        .map(Value::from)
        .unwrap_or_else(|_| json!(id))
}

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

fn completed() -> Value {
    json!({"operation_id": 0, "status": "completed"})
}

fn ok(result: Value, wrap: bool) -> Response {
    let body = if wrap {
        json!({"result": result, "status": "ok", "time": 0.0})
    } else {
        result
    };
    Response::json(200, body.to_string())
}

fn err(status: u16, message: &str) -> Response {
    Response::json(
        status,
        json!({"status": {"error": message}, "time": 0.0}).to_string(),
    )
}
