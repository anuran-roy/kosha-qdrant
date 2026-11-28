//! Payload indexing and filters for the Qdrant compatibility API.
//!
//! **Indexing** ([`index_fields`]). Each payload value is a Kosha field
//! named by its strict Qdrant path, one name per value type, so a native
//! clause never mixes types:
//!
//! - `city` (Keyword), `n~num` (Float), `ok~bool` (Boolean), `loc~geo`
//!   (GeoPoint, for a `{"lat", "lon"}` object), and `city~tok` (Keyword,
//!   each lowercased word of a string: Qdrant's default tokenizer);
//! - an array of objects is entered as `items[]`, so `items[].sku` is a
//!   name and `items.sku` (which Qdrant does not resolve through an
//!   array) is not; arrays of arrays are not indexed (Qdrant's conditions
//!   never match them);
//! - [`HAS_FIELD`] lists every path with a non-empty value and
//!   [`NULL_FIELD`] every path holding a null, so `is_empty` / `is_null`
//!   are exact native clauses.
//!
//! **Filtering** ([`plan`], [`matches`]). A Qdrant filter becomes a Kosha
//! clause that is either exact or a superset of the points Qdrant would
//! match (a `geo_distance` circle around a box or polygon, a nested filter
//! on flattened paths, "has a value" for full-text...). Every candidate is
//! then checked by [`matches`], a port of the reference evaluator in
//! `qdrant-client`'s local mode, so results follow Qdrant's semantics
//! whatever the native clause was. `Plan::exact` only lets `count` and
//! `delete` skip that check.

use std::collections::{BTreeSet, HashSet};

use serde_json::{json, Map, Value};

type Err = (u16, String);

pub(super) const HAS_FIELD: &str = "~has";
pub(super) const NULL_FIELD: &str = "~null";

/// Earth's mean radius in meters, as Qdrant's haversine uses.
const EARTH_RADIUS_M: f64 = 6_371_008.8;

// ─── Indexing ───────────────────────────────────────────────────────────────

/// The Kosha fields that index `payload`.
pub(super) fn index_fields(payload: &Value) -> Vec<Value> {
    let mut ix = Indexer::default();
    if let Value::Object(o) = payload {
        for (k, v) in o {
            if plain_key(k) {
                ix.value(k, v);
            }
        }
    }
    let mut fields = ix.fields;
    fields.extend(ix.has.into_iter().map(|p| keyword(HAS_FIELD, &p)));
    fields.extend(ix.null.into_iter().map(|p| keyword(NULL_FIELD, &p)));
    fields
}

/// Keys Qdrant addresses without quoting, and that cannot collide with
/// the type suffixes or the adapter's own `~` fields.
fn plain_key(k: &str) -> bool {
    !k.is_empty() && !k.contains(['.', '[', ']', '"', '~'])
}

fn keyword(name: &str, value: &str) -> Value {
    json!({"name": name, "field_type": "Keyword", "value": value})
}

#[derive(Default)]
struct Indexer {
    fields: Vec<Value>,
    has: BTreeSet<String>,
    null: BTreeSet<String>,
}

impl Indexer {
    /// A value a Qdrant key resolves to at `path`.
    fn value(&mut self, path: &str, v: &Value) {
        if !value_is_empty(v) {
            self.has.insert(path.to_string());
        }
        if value_is_null(v) {
            self.null.insert(path.to_string());
        }
        match v {
            Value::Array(items) => {
                for item in items {
                    match item {
                        Value::Object(o) => {
                            self.geo(path, item);
                            self.children(&format!("{path}[]"), o);
                        }
                        Value::Array(_) | Value::Null => {}
                        scalar => self.scalar(path, scalar),
                    }
                }
            }
            Value::Object(o) => {
                self.geo(path, v);
                self.children(path, o);
            }
            Value::Null => {}
            scalar => self.scalar(path, scalar),
        }
    }

    fn children(&mut self, path: &str, o: &Map<String, Value>) {
        for (k, v) in o {
            if plain_key(k) {
                self.value(&format!("{path}.{k}"), v);
            }
        }
    }

    fn geo(&mut self, path: &str, v: &Value) {
        if let Some((lat, lon)) = geo_point(v) {
            if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
                self.fields.push(
                    json!({"name": format!("{path}~geo"), "field_type": "GeoPoint",
                                        "value": format!("{lat},{lon}")}),
                );
            }
        }
    }

    fn scalar(&mut self, path: &str, v: &Value) {
        let (name, ty, value) = match v {
            Value::String(s) => {
                let tokens: BTreeSet<String> = Tokenizer::default().split(s).into_iter().collect();
                for t in tokens {
                    self.fields.push(keyword(&format!("{path}~tok"), &t));
                }
                (path.to_string(), "Keyword", s.clone())
            }
            Value::Bool(b) => (format!("{path}~bool"), "Boolean", b.to_string()),
            Value::Number(n) => (format!("{path}~num"), "Float", n.to_string()),
            _ => return,
        };
        self.fields
            .push(json!({"name": name, "field_type": ty, "value": value}));
    }
}

// ─── Planning ───────────────────────────────────────────────────────────────

pub(super) struct Plan {
    /// Kosha filter: exact when `exact`, else a superset.
    pub native: Value,
    /// The Qdrant filter every candidate is checked against.
    pub filter: Option<Value>,
    /// Whether `native` alone already selects exactly Qdrant's points.
    pub exact: bool,
    /// The collection's `payload_schema` (`null` when no condition needs it).
    pub schema: Value,
}

/// `None` / `null` plans to `match_all`. `schema`: the collection's
/// `payload_schema` (a `text` index's tokenizer decides whether the
/// `~tok` words narrow a full-text match).
pub(super) fn plan(filter: Option<&Value>, schema: &Value) -> Result<Plan, Err> {
    let Some(f) = filter.filter(|f| !f.is_null()) else {
        return Ok(Plan {
            native: json!({"match_all": {}}),
            filter: None,
            exact: true,
            schema: Value::Null,
        });
    };
    let (native, exact) = filter_clause(
        f,
        &Ctx {
            nested: false,
            schema,
        },
    )?;
    Ok(Plan {
        native,
        filter: Some(f.clone()),
        exact,
        schema: schema.clone(),
    })
}

fn list(f: &Value, key: &str) -> Vec<Value> {
    match &f[key] {
        Value::Null => vec![],
        Value::Array(a) => a.clone(),
        one => vec![one.clone()],
    }
}

fn match_all() -> (Value, bool) {
    (json!({"match_all": {}}), false)
}

/// A Qdrant `Filter` → (Kosha clause, exact).
#[derive(Clone, Copy)]
struct Ctx<'a> {
    /// Inside a nested filter, where conditions apply to one array element.
    nested: bool,
    schema: &'a Value,
}

fn filter_clause(f: &Value, cx: &Ctx) -> Result<(Value, bool), Err> {
    let sub = |conds: Vec<Value>| -> Result<Vec<(Value, bool)>, Err> {
        conds.iter().map(|c| condition(c, cx)).collect()
    };
    let mut exact = true;
    let mut musts = Vec::new();
    for (clause, e) in sub(list(f, "must"))? {
        exact &= e;
        musts.push(clause);
    }
    let should = sub(list(f, "should"))?;
    if !should.is_empty() {
        // A superset of each branch is a superset of their union.
        exact &= should.iter().all(|(_, e)| *e);
        let any: Vec<Value> = should.into_iter().map(|(c, _)| c).collect();
        musts.push(json!({"bool": {"should": any, "minimum_should_match": 1}}));
    }
    if let Some(m) = f.get("min_should").filter(|m| !m.is_null()) {
        let conds = sub(list(m, "conditions"))?;
        if conds.iter().all(|(_, e)| *e) {
            let any: Vec<Value> = conds.into_iter().map(|(c, _)| c).collect();
            let min = m["min_count"].as_u64().unwrap_or(1);
            musts.push(json!({"bool": {"should": any, "minimum_should_match": min}}));
        } else {
            // A count over inexact branches has no safe superset but "all".
            exact = false;
        }
    }
    // `NOT x` ⊇ `NOT y` only when x ⊆ y: keep the exact negations, drop
    // the rest (dropping a negation widens the set).
    let mut nots = Vec::new();
    for (clause, e) in sub(list(f, "must_not"))? {
        if e {
            nots.push(clause);
        } else {
            exact = false;
        }
    }
    Ok((json!({"bool": {"must": musts, "must_not": nots}}), exact))
}

/// One Qdrant `Condition` → (Kosha clause, exact).
fn condition(c: &Value, cx: &Ctx) -> Result<(Value, bool), Err> {
    let unsupported = || (400, format!("unsupported filter condition: {c}"));
    if ["must", "should", "must_not", "min_should"]
        .iter()
        .any(|k| c.get(*k).is_some())
    {
        return filter_clause(c, cx);
    }
    if let Some(f) = c.get("filter") {
        return filter_clause(f, cx);
    }
    if let Some(ids) = c.get("has_id") {
        if cx.nested {
            // Qdrant matches no point id inside a nested filter.
            return Ok(match_all());
        }
        let ids: Vec<String> = ids
            .as_array()
            .ok_or_else(unsupported)?
            .iter()
            .filter_map(super::id_string)
            .collect();
        return Ok((json!({"terms": {super::ID_FIELD: ids}}), true));
    }
    if let Some(key) = c.pointer("/is_empty/key").and_then(Value::as_str) {
        return is_empty(key, true);
    }
    if let Some(key) = c.pointer("/is_null/key").and_then(Value::as_str) {
        return is_null(key, true);
    }
    if let Some(n) = c.get("nested") {
        let key = n["key"].as_str().ok_or_else(unsupported)?;
        let key = key.strip_suffix("[]").unwrap_or(key);
        // The nested conditions on `key[].sub`, each on its own: a
        // superset of "one element satisfies them all".
        let prefixed = prefix_keys(&n["filter"], &format!("{key}[]"));
        let (clause, _) = filter_clause(
            &prefixed,
            &Ctx {
                nested: true,
                ..*cx
            },
        )?;
        return Ok((clause, false));
    }
    let key = c["key"].as_str().ok_or_else(unsupported)?;
    parse_path(key).ok_or_else(|| (400, format!("unsupported payload key `{key}`")))?;
    let (name, exact_name) = native_name(key);
    if let Some(flag) = c.get("is_empty").and_then(Value::as_bool) {
        return is_empty(key, flag);
    }
    if let Some(flag) = c.get("is_null").and_then(Value::as_bool) {
        return is_null(key, flag);
    }
    if name.contains('~') {
        return Ok(match_all());
    }
    let has = || (json!({"term": {HAS_FIELD: name}}), false);
    if let Some(m) = c.get("match") {
        if let Some(v) = m.get("value") {
            return Ok(term(&name, std::slice::from_ref(v), exact_name));
        }
        if let Some(v) = m.get("any") {
            return Ok(term(
                &name,
                v.as_array().ok_or_else(unsupported)?,
                exact_name,
            ));
        }
        if m.get("except").is_some() {
            // "Some non-null value is not in the list": has a value.
            return Ok(has());
        }
        if let Some(p) = m.get("prefix").and_then(Value::as_str) {
            return Ok((json!({"prefix": {name: p}}), false));
        }
        // Full-text: the query's words among the `~tok` words, when the
        // key is matched with the default tokenizer those were cut with.
        let words = |q: &Value| -> Option<Vec<String>> {
            let words = Tokenizer::default().split(q.as_str()?);
            let default = Tokenizer::for_key(cx.schema, key) == Tokenizer::default();
            (default && exact_name && !words.is_empty()).then_some(words)
        };
        let tok = format!("{name}~tok");
        for k in ["text", "phrase"] {
            if let Some(q) = m.get(k) {
                return Ok(match words(q) {
                    Some(w) => {
                        let all: Vec<Value> =
                            w.iter().map(|t| json!({"term": {&tok: t}})).collect();
                        (json!({"bool": {"must": all}}), false)
                    }
                    None => has(),
                });
            }
        }
        if let Some(q) = m.get("text_any") {
            return Ok(match words(q) {
                Some(w) => (json!({"terms": {tok: w}}), false),
                None => has(),
            });
        }
        if m.get("substring").is_some() {
            return Ok(has());
        }
        return Err(unsupported());
    }
    if let Some(r) = c.get("range") {
        let bounds: Map<String, Value> = ["gt", "gte", "lt", "lte"]
            .iter()
            .filter_map(|k| {
                r.get(*k)
                    .filter(|v| !v.is_null())
                    .map(|v| (k.to_string(), v.clone()))
            })
            .collect();
        if bounds.values().all(Value::is_number) {
            let bounds: Map<String, Value> = bounds
                .into_iter()
                .map(|(k, v)| (k, json!(v.to_string())))
                .collect();
            return Ok((
                json!({"range": {format!("{name}~num"): bounds}}),
                exact_name,
            ));
        }
        // A datetime range: Qdrant parses the stored strings.
        return Ok(has());
    }
    let geo = format!("{name}~geo");
    if let Some(g) = c.get("geo_radius") {
        let center = geo_point(&g["center"]).ok_or_else(unsupported)?;
        let radius = g["radius"].as_f64().ok_or_else(unsupported)?;
        return Ok((covering_circle(&geo, center, radius), false));
    }
    if let Some(g) = c.get("geo_bounding_box") {
        let tl = geo_point(&g["top_left"]).ok_or_else(unsupported)?;
        let br = geo_point(&g["bottom_right"]).ok_or_else(unsupported)?;
        if tl.1 > br.1 {
            // Crosses the antimeridian: no small covering circle.
            return Ok((json!({"exists": {"field": geo}}), false));
        }
        let ring = [tl, (tl.0, br.1), br, (br.0, tl.1)];
        return Ok((covering(&geo, &ring), false));
    }
    if let Some(g) = c.get("geo_polygon") {
        let ring = ring(&g["exterior"]);
        if ring.len() < 3 {
            return Err(unsupported());
        }
        return Ok((covering(&geo, &ring), false));
    }
    if let Some(vc) = c.get("values_count") {
        let b = |k: &str| vc[k].as_f64();
        let zero_ok = b("lt").is_none_or(|x| 0.0 < x)
            && b("lte").is_none_or(|x| 0.0 <= x)
            && b("gt").is_none_or(|x| 0.0 > x)
            && b("gte").is_none_or(|x| 0.0 >= x);
        return Ok(if zero_ok || !exact_name {
            match_all()
        } else {
            has()
        });
    }
    Err(unsupported())
}

/// `match.value` / `match.any`: strings and bools have their own exact
/// columns; an integer also matches an equal float in `~num`, which
/// Qdrant does not.
fn term(name: &str, targets: &[Value], exact_name: bool) -> (Value, bool) {
    let mut clauses = Vec::new();
    let mut exact = exact_name;
    for t in targets {
        match t {
            Value::String(s) => clauses.push(json!({"term": {name: s}})),
            Value::Bool(b) => {
                clauses.push(json!({"term": {format!("{name}~bool"): b.to_string()}}))
            }
            Value::Number(n) => {
                exact = false;
                clauses.push(json!({"term": {format!("{name}~num"): n.to_string()}}));
            }
            _ => exact = false,
        }
    }
    (
        json!({"bool": {"should": clauses, "minimum_should_match": 1}}),
        exact,
    )
}

fn is_empty(key: &str, flag: bool) -> Result<(Value, bool), Err> {
    marker(key, HAS_FIELD, !flag)
}

fn is_null(key: &str, flag: bool) -> Result<(Value, bool), Err> {
    marker(key, NULL_FIELD, flag)
}

/// `term marker=key` (or its negation): exact for a plain path, which is
/// exactly what the indexer records.
fn marker(key: &str, field: &str, present: bool) -> Result<(Value, bool), Err> {
    parse_path(key).ok_or_else(|| (400, format!("unsupported payload key `{key}`")))?;
    let (name, exact) = native_name(key);
    if !exact || name.contains('~') {
        return Ok(match_all());
    }
    let t = json!({"term": {field: name}});
    Ok((
        if present {
            t
        } else {
            json!({"bool": {"must_not": [t]}})
        },
        true,
    ))
}

/// The indexed name a key's values live under, and whether it is exactly
/// the key's values (`a[0].b` and `tags[]` widen to `a[].b` and `tags`).
fn native_name(key: &str) -> (String, bool) {
    let mut exact = true;
    let mut out = String::new();
    let mut rest = key;
    while let Some(i) = rest.find('[') {
        out.push_str(&rest[..i]);
        let close = rest[i..].find(']').map_or(rest.len(), |j| i + j);
        if &rest[i..=close.min(rest.len() - 1)] != "[]" {
            exact = false;
        }
        out.push_str("[]");
        rest = &rest[(close + 1).min(rest.len())..];
    }
    out.push_str(rest);
    if let Some(stripped) = out.strip_suffix("[]") {
        exact = false;
        out = stripped.to_string();
    }
    (out, exact)
}

/// The filter with every condition `key` under `prefix.`.
fn prefix_keys(f: &Value, prefix: &str) -> Value {
    match f {
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, v)| match (k.as_str(), v) {
                    ("key", Value::String(s)) => (k.clone(), json!(format!("{prefix}.{s}"))),
                    _ => (k.clone(), prefix_keys(v, prefix)),
                })
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(|v| prefix_keys(v, prefix)).collect()),
        v => v.clone(),
    }
}

// ─── Geo ────────────────────────────────────────────────────────────────────

/// A geo point: an object with finite numeric `lat` and `lon`.
fn geo_point(v: &Value) -> Option<(f64, f64)> {
    let num = |k: &str| v.get(k).filter(|n| n.is_number()).and_then(Value::as_f64);
    let (lat, lon) = (num("lat")?, num("lon")?);
    (lat.is_finite() && lon.is_finite()).then_some((lat, lon))
}

fn ring(r: &Value) -> Vec<(f64, f64)> {
    r["points"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(geo_point)
        .collect()
}

fn haversine(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (la1, lo1, la2, lo2) = (
        a.0.to_radians(),
        a.1.to_radians(),
        b.0.to_radians(),
        b.1.to_radians(),
    );
    let h = ((la2 - la1) / 2.0).sin().powi(2)
        + la1.cos() * la2.cos() * ((lo2 - lo1) / 2.0).sin().powi(2);
    2.0 * EARTH_RADIUS_M * h.sqrt().asin()
}

/// A `geo_distance` circle a little larger than `radius`, so Kosha's own
/// rounding never drops a point [`matches`] would keep.
fn covering_circle(field: &str, (lat, lon): (f64, f64), radius: f64) -> Value {
    json!({"geo_distance": {"distance": radius * 1.02 + 10.0, field: {"lat": lat, "lon": lon}}})
}

/// A circle around a lat/lon outline (Qdrant's shapes are straight in
/// degrees), sampled densely along each edge.
fn covering(field: &str, ring: &[(f64, f64)]) -> Value {
    let n = ring.len() as f64;
    let center = (
        ring.iter().map(|p| p.0).sum::<f64>() / n,
        ring.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let mut radius: f64 = 0.0;
    for (i, a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        for s in 0..=256 {
            let t = f64::from(s) / 256.0;
            radius = radius.max(haversine(
                center,
                (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t),
            ));
        }
    }
    covering_circle(field, center, radius)
}

/// Qdrant's even-odd test, with its boundary rule (`ignore_boundary`:
/// on the exterior's edge is inside, on a hole's edge is not in the hole).
fn in_ring(pt: (f64, f64), ring: &[(f64, f64)], ignore_boundary: bool) -> bool {
    let mut ring = ring;
    if ring.len() > 1 && ring[0] == ring[ring.len() - 1] {
        ring = &ring[..ring.len() - 1];
    }
    if ring.is_empty() {
        return false;
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let ((xi, yi), (xj, yj)) = (ring[i], ring[j]);
        let on_boundary = pt.1 * (xi - xj) + yi * (xj - pt.0) + yj * (pt.0 - xi) == 0.0
            && (xi - pt.0) * (xj - pt.0) <= 0.0
            && (yi - pt.1) * (yj - pt.1) <= 0.0;
        if on_boundary {
            return !ignore_boundary;
        }
        if (yi > pt.1) != (yj > pt.1) && pt.0 < (xj - xi) * (pt.1 - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

// ─── Exact evaluation ───────────────────────────────────────────────────────

/// Whether the point passes the Qdrant filter `f`. `id` is `None` inside a
/// nested filter (no point id matches there). `schema` is the collection's
/// `payload_schema`, for the tokenizer of a `text` index.
pub(super) fn matches(f: &Value, payload: &Value, id: Option<&str>, schema: &Value) -> bool {
    let eval = |c: &Value| cond(c, payload, id, schema);
    let should = list(f, "should");
    let min_ok = match f.get("min_should").filter(|m| !m.is_null()) {
        Some(m) => {
            let hits = list(m, "conditions").iter().filter(|c| eval(c)).count();
            hits as u64 >= m["min_count"].as_u64().unwrap_or(1)
        }
        None => true,
    };
    list(f, "must").iter().all(eval)
        && !list(f, "must_not").iter().any(eval)
        // An empty `should` is no constraint.
        && (should.is_empty() || should.iter().any(eval))
        && min_ok
}

fn cond(c: &Value, payload: &Value, id: Option<&str>, schema: &Value) -> bool {
    if ["must", "should", "must_not", "min_should"]
        .iter()
        .any(|k| c.get(*k).is_some())
    {
        return matches(c, payload, id, schema);
    }
    if let Some(f) = c.get("filter") {
        return matches(f, payload, id, schema);
    }
    if let Some(ids) = c.get("has_id") {
        return id.is_some_and(|id| {
            ids.as_array()
                .into_iter()
                .flatten()
                .any(|i| super::id_string(i).as_deref() == Some(id))
        });
    }
    if let Some(key) = c.pointer("/is_empty/key").and_then(Value::as_str) {
        return check_is_empty(payload, key);
    }
    if let Some(key) = c.pointer("/is_null/key").and_then(Value::as_str) {
        return check_is_null(payload, key);
    }
    if let Some(n) = c.get("nested") {
        let key = n["key"].as_str().unwrap_or("");
        let key = if key.len() > 2 {
            key.strip_suffix("[]").unwrap_or(key)
        } else {
            key
        };
        let elements: Vec<&Value> = value_by_key(payload, key, false)
            .into_iter()
            .filter_map(Value::as_array)
            .flatten()
            .filter(|e| e.is_object())
            .collect();
        return elements
            .iter()
            .any(|e| matches(&n["filter"], e, None, schema));
    }
    let key = c["key"].as_str().unwrap_or("");
    if let Some(vc) = c.get("values_count") {
        return check_values_count(vc, &value_by_key(payload, key, false));
    }
    if let Some(flag) = c.get("is_empty").and_then(Value::as_bool) {
        return check_is_empty(payload, key) == flag;
    }
    if let Some(flag) = c.get("is_null").and_then(Value::as_bool) {
        return check_is_null(payload, key) == flag;
    }
    let values = value_by_key(payload, key, true);
    if let Some(m) = c.get("match") {
        return values.iter().any(|v| check_match(m, v, key, schema));
    }
    if let Some(r) = c.get("range") {
        return values.iter().any(|v| check_range(r, v));
    }
    if let Some(g) = c.get("geo_radius") {
        let (Some(center), Some(radius)) = (geo_point(&g["center"]), g["radius"].as_f64()) else {
            return false;
        };
        return values
            .iter()
            .filter_map(|v| geo_point(v))
            .any(|p| haversine(p, center) < radius);
    }
    if let Some(g) = c.get("geo_bounding_box") {
        let (Some(tl), Some(br)) = (geo_point(&g["top_left"]), geo_point(&g["bottom_right"]))
        else {
            return false;
        };
        return values
            .iter()
            .filter_map(|v| geo_point(v))
            .any(|(lat, lon)| {
                let lon_ok = if tl.1 > br.1 {
                    lon > tl.1 || lon < br.1
                } else {
                    tl.1 < lon && lon < br.1
                };
                lon_ok && tl.0 > lat && lat > br.0
            });
    }
    if let Some(g) = c.get("geo_polygon") {
        let exterior = ring(&g["exterior"]);
        let interiors: Vec<Vec<(f64, f64)>> = g["interiors"]
            .as_array()
            .into_iter()
            .flatten()
            .map(ring)
            .collect();
        return values.iter().filter_map(|v| geo_point(v)).any(|p| {
            in_ring(p, &exterior, true) && !interiors.iter().any(|r| in_ring(p, r, false))
        });
    }
    false
}

fn value_is_empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

fn value_is_null(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.iter().any(Value::is_null),
        _ => false,
    }
}

fn check_is_empty(payload: &Value, key: &str) -> bool {
    value_by_key(payload, key, false)
        .iter()
        .all(|v| value_is_empty(v))
}

fn check_is_null(payload: &Value, key: &str) -> bool {
    value_by_key(payload, key, false)
        .iter()
        .any(|v| value_is_null(v))
}

fn check_values_count(vc: &Value, values: &[&Value]) -> bool {
    let counts: Vec<usize> = if values.iter().all(|v| v.is_null()) {
        vec![0]
    } else {
        values
            .iter()
            .map(|v| match v {
                Value::Null => 0,
                Value::Array(a) => a.len(),
                _ => 1,
            })
            .collect()
    };
    let b = |k: &str| vc[k].as_f64();
    counts.iter().any(|&n| {
        let n = n as f64;
        b("lt").is_none_or(|x| n < x)
            && b("lte").is_none_or(|x| n <= x)
            && b("gt").is_none_or(|x| n > x)
            && b("gte").is_none_or(|x| n >= x)
    })
}

/// Exact match keeps bool, integer and float distinct.
fn values_match(v: &Value, t: &Value) -> bool {
    match (v, t) {
        (Value::Number(a), Value::Number(b)) => {
            if a.is_f64() != b.is_f64() {
                return false;
            }
            match (a.as_i64(), b.as_i64(), a.as_u64(), b.as_u64()) {
                (Some(x), Some(y), _, _) => x == y,
                (_, _, Some(x), Some(y)) => x == y,
                _ => a.as_f64() == b.as_f64() && a.is_f64(),
            }
        }
        _ => v == t,
    }
}

fn check_match(m: &Value, v: &Value, key: &str, schema: &Value) -> bool {
    if let Some(t) = m.get("value") {
        return values_match(v, t);
    }
    if let Some(any) = m.get("any").and_then(Value::as_array) {
        return any.iter().any(|t| values_match(v, t));
    }
    if let Some(except) = m.get("except").and_then(Value::as_array) {
        return !v.is_null() && !except.iter().any(|t| values_match(v, t));
    }
    let Some(text) = v.as_str() else {
        return false;
    };
    if let Some(p) = m.get("prefix").and_then(Value::as_str) {
        return text.starts_with(p);
    }
    if let Some(s) = m.get("substring").and_then(Value::as_str) {
        return text.contains(s);
    }
    let ix = Tokenizer::for_key(schema, key);
    if let Some(q) = m.get("text").and_then(Value::as_str) {
        let doc: HashSet<String> = ix.doc(text).into_iter().collect();
        let query = ix.query(q);
        return !query.is_empty() && query.iter().all(|w| ix.contains(&doc, w));
    }
    if let Some(q) = m.get("text_any").and_then(Value::as_str) {
        let doc: HashSet<String> = ix.doc(text).into_iter().collect();
        return ix.query(q).iter().any(|w| ix.contains(&doc, w));
    }
    if let Some(q) = m.get("phrase").and_then(Value::as_str) {
        let (doc, phrase) = (ix.doc(text), ix.query(q));
        return !phrase.is_empty() && doc.windows(phrase.len()).any(|w| w == phrase.as_slice());
    }
    false
}

/// `Range` over numbers (never bools); `DatetimeRange` (string bounds)
/// over strings that parse as datetimes, naive ones in UTC.
fn check_range(r: &Value, v: &Value) -> bool {
    let bound = |k: &str| r.get(k).filter(|b| !b.is_null());
    let datetime = ["gt", "gte", "lt", "lte"]
        .iter()
        .any(|k| bound(k).is_some_and(Value::is_string));
    let x = if datetime {
        match v.as_str().and_then(parse_datetime) {
            Some(us) => us as f64,
            None => return false,
        }
    } else {
        match v {
            Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
            _ => return false,
        }
    };
    let b = |k: &str| -> Option<f64> {
        let b = bound(k)?;
        Some(if datetime {
            b.as_str()
                .and_then(parse_datetime)
                .map_or(f64::NAN, |us| us as f64)
        } else {
            b.as_f64().unwrap_or(f64::NAN)
        })
    };
    b("lt").is_none_or(|y| x < y)
        && b("lte").is_none_or(|y| x <= y)
        && b("gt").is_none_or(|y| x > y)
        && b("gte").is_none_or(|y| x >= y)
}

// ─── JSON paths ─────────────────────────────────────────────────────────────

enum PathItem {
    Key(String),
    Index(usize),
    Wildcard,
}

/// `a.b[].c[0]` → items; `None` for what Qdrant would reject, and for
/// quoted keys, which this API does not serve.
fn parse_path(key: &str) -> Option<Vec<PathItem>> {
    let mut items = Vec::new();
    for seg in key.split('.') {
        let (name, mut rest) = seg.split_at(seg.find('[').unwrap_or(seg.len()));
        if name.is_empty() || name.contains(['"', ']']) {
            return None;
        }
        items.push(PathItem::Key(name.to_string()));
        while !rest.is_empty() {
            let close = rest.find(']')?;
            let inner = &rest[1..close];
            items.push(if inner.is_empty() {
                PathItem::Wildcard
            } else {
                PathItem::Index(inner.parse().ok()?)
            });
            rest = &rest[close + 1..];
            if !rest.is_empty() && !rest.starts_with('[') {
                return None;
            }
        }
    }
    Some(items)
}

/// The values `key` selects; `flat` unwraps a selected array one level,
/// as Qdrant does for match / range / geo conditions.
fn value_by_key<'a>(payload: &'a Value, key: &str, flat: bool) -> Vec<&'a Value> {
    fn walk<'a>(data: &'a Value, items: &[PathItem], flat: bool, out: &mut Vec<&'a Value>) {
        let Some((first, rest)) = items.split_first() else {
            match data {
                Value::Array(a) if flat => out.extend(a.iter()),
                d => out.push(d),
            }
            return;
        };
        match (first, data) {
            (PathItem::Key(k), Value::Object(o)) => {
                if let Some(v) = o.get(k) {
                    walk(v, rest, flat, out);
                }
            }
            (PathItem::Index(i), Value::Array(a)) => {
                if let Some(v) = a.get(*i) {
                    walk(v, rest, flat, out);
                }
            }
            (PathItem::Wildcard, Value::Array(a)) => {
                a.iter().for_each(|v| walk(v, rest, flat, out));
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    if let Some(items) = parse_path(key) {
        walk(payload, &items, flat, &mut out);
    }
    out
}

// ─── Full-text ──────────────────────────────────────────────────────────────

/// Qdrant's tokenizer for a key: a `text` index's settings, or the default
/// word tokenizer (lowercased) that a field without one is matched with.
#[derive(PartialEq)]
struct Tokenizer {
    prefix: bool,
    whitespace: bool,
    lowercase: bool,
    min_len: usize,
    max_len: usize,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Tokenizer::for_key(&Value::Null, "")
    }
}

impl Tokenizer {
    fn for_key(schema: &Value, key: &str) -> Self {
        let p = schema
            .get(key)
            .filter(|s| s["type"] == "text")
            .cloned()
            .unwrap_or(Value::Null);
        let tokenizer = p["tokenizer"].as_str().unwrap_or("word");
        Tokenizer {
            prefix: tokenizer == "prefix",
            whitespace: tokenizer == "whitespace",
            lowercase: p["lowercase"].as_bool().unwrap_or(true),
            min_len: p["min_token_len"].as_u64().unwrap_or(0) as usize,
            max_len: p["max_token_len"]
                .as_u64()
                .map_or(usize::MAX, |n| n as usize),
        }
    }

    fn split(&self, text: &str) -> Vec<String> {
        let text = if self.lowercase {
            text.to_lowercase()
        } else {
            text.to_string()
        };
        let words: Vec<&str> = if self.whitespace {
            text.split_whitespace().collect()
        } else {
            text.split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .collect()
        };
        words.into_iter().map(str::to_string).collect()
    }

    fn len_ok(&self, w: &str) -> bool {
        (self.min_len..=self.max_len).contains(&w.chars().count())
    }

    /// A stored value's tokens, in order (a `prefix` index keeps whole
    /// words and matches query tokens as their prefixes).
    fn doc(&self, text: &str) -> Vec<String> {
        let words = self.split(text);
        if self.prefix {
            return words;
        }
        words.into_iter().filter(|w| self.len_ok(w)).collect()
    }

    fn query(&self, text: &str) -> Vec<String> {
        self.split(text)
            .into_iter()
            .map(|w| {
                if self.prefix {
                    w.chars().take(self.max_len).collect()
                } else {
                    w
                }
            })
            .filter(|w: &String| {
                if self.prefix {
                    w.chars().count() >= self.min_len
                } else {
                    self.len_ok(w)
                }
            })
            .collect()
    }

    fn contains(&self, doc: &HashSet<String>, w: &str) -> bool {
        if self.prefix {
            doc.iter().any(|d| d.starts_with(w))
        } else {
            doc.contains(w)
        }
    }
}

/// The text index settings this API reproduces; others are refused rather
/// than matched differently from Qdrant.
pub(super) fn check_index_schema(schema: &Value) -> Result<(), Err> {
    if schema["type"] != "text" {
        return Ok(());
    }
    let tokenizer = schema["tokenizer"].as_str().unwrap_or("word");
    if !["word", "whitespace", "prefix"].contains(&tokenizer) {
        return Err((400, format!("text index tokenizer `{tokenizer}` is not supported (word, whitespace, prefix are)")));
    }
    for k in ["stopwords", "stemmer", "ascii_folding"] {
        if !schema[k].is_null() && schema[k] != false {
            return Err((400, format!("text index option `{k}` is not supported")));
        }
    }
    Ok(())
}

// ─── Datetimes ──────────────────────────────────────────────────────────────

/// Microseconds since the epoch for the formats Qdrant accepts:
/// `YYYY-MM-DD`, then optionally `T` or a space, `HH:MM[:SS[.fraction]]`,
/// then optionally an offset (`Z`, `±HH:MM`, `±HHMM`, ` UTC`; a space may
/// precede it). No offset means UTC.
pub(super) fn parse_datetime(s: &str) -> Option<i64> {
    let s = s.trim_start();
    let b = s.as_bytes();
    let num = |from: usize, len: usize| -> Option<i64> {
        let part = s.get(from..from + len)?;
        part.bytes()
            .all(|c| c.is_ascii_digit())
            .then(|| part.parse().ok())?
    };
    let (y, mo, d) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    if b.get(4) != Some(&b'-') || b.get(7) != Some(&b'-') || !(1..=12).contains(&mo) {
        return None;
    }
    let mut micros = days_from_civil(y, mo, d)? * 86_400_000_000;
    let mut i = 10;
    if i == b.len() {
        return Some(micros);
    }
    if b[i] != b'T' && b[i] != b' ' {
        return None;
    }
    let (h, mi) = (num(i + 1, 2)?, num(i + 4, 2)?);
    if b.get(i + 3) != Some(&b':') || h > 23 || mi > 59 {
        return None;
    }
    micros += (h * 3600 + mi * 60) * 1_000_000;
    i += 6;
    if b.get(i) == Some(&b':') {
        let sec = num(i + 1, 2)?;
        if sec > 60 {
            return None;
        }
        micros += sec * 1_000_000;
        i += 3;
        if b.get(i) == Some(&b'.') {
            let digits = b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
            if digits == 0 {
                return None;
            }
            let frac = &s[i + 1..i + 1 + digits.min(6)];
            micros += frac.parse::<i64>().ok()? * 10_i64.pow(6 - frac.len() as u32);
            i += 1 + digits;
        }
    }
    let mut rest = &s[i..];
    if rest.is_empty() {
        return Some(micros);
    }
    if rest == " UTC" || rest == "Z" || rest == "z" {
        return Some(micros);
    }
    rest = rest.strip_prefix(' ').unwrap_or(rest);
    let sign = match rest.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let digits: String = rest[1..].chars().filter(|c| *c != ':').collect();
    if digits.len() != 4 || !digits.bytes().all(|c| c.is_ascii_digit()) || rest.len() > 6 {
        return None;
    }
    let (oh, om): (i64, i64) = (digits[..2].parse().ok()?, digits[2..].parse().ok()?);
    Some(micros - sign * (oh * 3600 + om * 60) * 1_000_000)
}

/// Days since 1970-01-01 (Howard Hinnant's algorithm), validating the day.
fn days_from_civil(y: i64, m: i64, d: i64) -> Option<i64> {
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let dim = [
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if d < 1 || d > dim[(m - 1) as usize] {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datetimes_parse_like_qdrant() {
        let utc = parse_datetime("2024-03-01T00:00:00Z").unwrap();
        assert_eq!(parse_datetime("2024-03-01"), Some(utc));
        assert_eq!(parse_datetime("2024-03-01 00:00"), Some(utc));
        assert_eq!(parse_datetime("2024-03-01T01:00:00+01:00"), Some(utc));
        assert_eq!(parse_datetime("2024-03-01T01:00:00 +0100"), Some(utc));
        assert_eq!(parse_datetime("2024-03-01 00:00:00 UTC"), Some(utc));
        assert_eq!(
            parse_datetime("2024-03-01T00:00:00.123456789").unwrap() - utc,
            123_456
        );
        assert_eq!(utc, 1_709_251_200_000_000);
        assert_eq!(parse_datetime("2024-02-30"), None);
        assert_eq!(parse_datetime("nope"), None);
    }

    #[test]
    fn native_names() {
        assert_eq!(native_name("a.b"), ("a.b".into(), true));
        assert_eq!(native_name("items[].sku"), ("items[].sku".into(), true));
        assert_eq!(native_name("items[0].sku"), ("items[].sku".into(), false));
        assert_eq!(native_name("tags[]"), ("tags".into(), false));
    }
}
