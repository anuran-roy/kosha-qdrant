"""Differential test: Kosha's Qdrant API vs qdrant-client's local mode (reference semantics)."""
import random, math, sys
from qdrant_client import QdrantClient, models as m
random.seed(7)
import os
kosha = QdrantClient(url=os.environ.get("KOSHA_URL", "http://localhost:8080"), api_key=os.environ.get("KOSHA_API_KEY", "sk-test"), https=False, check_compatibility=False, timeout=120)
ref = QdrantClient(":memory:")
COL = "difftest"; DIM = 8
WORDS = "breach contract merger antitrust review court appeal damages patent license fraud tax".split()
CITIES = [("Berlin",52.52,13.40),("London",51.51,-0.13),("Paris",48.86,2.35),("NYC",40.71,-74.0),("Tokyo",35.68,139.69),("Sydney",-33.87,151.21),("Fiji",-17.7,178.0),("Samoa",-13.8,-172.1)]
def payload(i):
    c = random.choice(CITIES)
    p = {
      "title": " ".join(random.sample(WORDS, random.randint(1,5))).capitalize() + random.choice(["", ".", "!", ", inc"]),
      "city": c[0], "loc": {"lat": c[1] + random.uniform(-0.5,0.5), "lon": c[2] + random.uniform(-0.5,0.5)},
      "n": random.choice([random.randint(0,20), round(random.uniform(0,20),2)]),
      "tags": random.sample(["eu","us","asia","legal","tech","x"], random.randint(0,3)),
      "items": [{"sku": random.choice("abcd"), "q": random.randint(0,9)} for _ in range(random.randint(0,3))],
      "ok": random.choice([True, False]),
    }
    if i % 7 == 0: p["maybe"] = None
    if i % 5 == 0: del p["tags"]
    return p
pts = [m.PointStruct(id=i, vector=[random.gauss(0,1) for _ in range(DIM)], payload=payload(i)) for i in range(1, 401)]
for c in (kosha, ref):
    if c.collection_exists(COL): c.delete_collection(COL)
    c.create_collection(COL, vectors_config=m.VectorParams(size=DIM, distance=m.Distance.COSINE))
    for j in range(0, len(pts), 100): c.upsert(COL, points=pts[j:j+100])
    c.create_payload_index(COL, "title", m.TextIndexParams(type="text", tokenizer=m.TokenizerType.WORD, lowercase=True))

F, FC = m.Filter, m.FieldCondition
box = m.GeoBoundingBox(top_left=m.GeoPoint(lat=55, lon=-5), bottom_right=m.GeoPoint(lat=45, lon=15))
poly = m.GeoPolygon(exterior=m.GeoLineString(points=[m.GeoPoint(lat=50,lon=-2), m.GeoPoint(lat=54,lon=-2), m.GeoPoint(lat=54,lon=15), m.GeoPoint(lat=50,lon=15), m.GeoPoint(lat=50,lon=-2)]),
                    interiors=[m.GeoLineString(points=[m.GeoPoint(lat=51,lon=12), m.GeoPoint(lat=53,lon=12), m.GeoPoint(lat=53,lon=14.5), m.GeoPoint(lat=51,lon=14.5), m.GeoPoint(lat=51,lon=12)])])
anti = m.GeoBoundingBox(top_left=m.GeoPoint(lat=0, lon=170), bottom_right=m.GeoPoint(lat=-40, lon=-170))
filters = {
 "text one word": F(must=[FC(key="title", match=m.MatchText(text="contract"))]),
 "text two words (AND)": F(must=[FC(key="title", match=m.MatchText(text="Merger review"))]),
 "text no match": F(must=[FC(key="title", match=m.MatchText(text="zebra"))]),
 "text under must_not": F(must_not=[FC(key="title", match=m.MatchText(text="fraud"))]),
 "text in should + native": F(should=[FC(key="title", match=m.MatchText(text="patent")), FC(key="city", match=m.MatchValue(value="Paris"))]),
 "text substring (no index)": F(must=[FC(key="city", match=m.MatchText(text="ond"))]),
 "geo radius 50km Berlin": F(must=[FC(key="loc", geo_radius=m.GeoRadius(center=m.GeoPoint(lat=52.52, lon=13.40), radius=50000))]),
 "geo radius 1000km Paris": F(must=[FC(key="loc", geo_radius=m.GeoRadius(center=m.GeoPoint(lat=48.86, lon=2.35), radius=1_000_000))]),
 "geo bbox europe": F(must=[FC(key="loc", geo_bounding_box=box)]),
 "geo bbox antimeridian": F(must=[FC(key="loc", geo_bounding_box=anti)]),
 "geo polygon w/ hole": F(must=[FC(key="loc", geo_polygon=poly)]),
 "geo must_not radius": F(must_not=[FC(key="loc", geo_radius=m.GeoRadius(center=m.GeoPoint(lat=35.68, lon=139.69), radius=100000))]),
 "values_count tags>=2": F(must=[FC(key="tags", values_count=m.ValuesCount(gte=2))]),
 "values_count tags<1": F(must=[FC(key="tags", values_count=m.ValuesCount(lt=1))]),
 "values_count items==2": F(must=[FC(key="items", values_count=m.ValuesCount(gte=2, lte=2))]),
 "nested sku=b & q>=5": F(must=[m.NestedCondition(nested=m.Nested(key="items", filter=F(must=[FC(key="sku", match=m.MatchValue(value="b")), FC(key="q", range=m.Range(gte=5))])))]),
 "flattened sku=b & q>=5 (not nested)": F(must=[FC(key="items[].sku", match=m.MatchValue(value="b")), FC(key="items[].q", range=m.Range(gte=5))]),
 "must_not nested": F(must_not=[m.NestedCondition(nested=m.Nested(key="items", filter=F(must=[FC(key="sku", match=m.MatchValue(value="a"))])))]),
 "is_null maybe": F(must=[m.IsNullCondition(is_null=m.PayloadField(key="maybe"))]),
 "is_empty tags": F(must=[m.IsEmptyCondition(is_empty=m.PayloadField(key="tags"))]),
 "min_should 2 of 3 w/ text": F(min_should=m.MinShould(min_count=2, conditions=[FC(key="title", match=m.MatchText(text="court")), FC(key="ok", match=m.MatchValue(value=True)), FC(key="n", range=m.Range(gt=10))])),
 "native: n range + tags any": F(must=[FC(key="n", range=m.Range(gte=3.5, lt=12)), FC(key="tags", match=m.MatchAny(any=["eu","tech"]))]),
 "native: except": F(must=[FC(key="city", match=m.MatchExcept(**{"except": ["Berlin","NYC"]}))]),
 "combo geo+text+nested": F(must=[FC(key="loc", geo_bounding_box=box), FC(key="title", match=m.MatchText(text="review"))], should=[m.NestedCondition(nested=m.Nested(key="items", filter=F(must=[FC(key="q", range=m.Range(lte=3))])))]),
}
fails = 0
q = [random.gauss(0,1) for _ in range(DIM)]
for name, f in filters.items():
    want_c = ref.count(COL, count_filter=f, exact=True).count
    got_c = kosha.count(COL, count_filter=f, exact=True).count
    want_s, off = set(), None
    while True:
        r, off = ref.scroll(COL, scroll_filter=f, limit=37, offset=off); want_s |= {p.id for p in r}
        if off is None: break
    got_s, off = set(), None; pages = 0
    while True:
        r, off = kosha.scroll(COL, scroll_filter=f, limit=37, offset=off); got_s |= {p.id for p in r}; pages += 1
        if off is None or pages > 50: break
    want_q = [p.id for p in ref.query_points(COL, query=q, query_filter=f, limit=10).points]
    got_q = [p.id for p in kosha.query_points(COL, query=q, query_filter=f, limit=10).points]
    ok = want_c == got_c and want_s == got_s and want_q == got_q
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name:38s} count {got_c}/{want_c}  scroll {len(got_s)}/{len(want_s)}  knn top10 {'same' if want_q==got_q else (got_q, want_q)}")
    if want_s != got_s: print("   missing", sorted(want_s-got_s)[:10], "extra", sorted(got_s-want_s)[:10])
# delete by residual filter
f = filters["nested sku=b & q>=5"]
for c in (kosha, ref): c.delete(COL, points_selector=m.FilterSelector(filter=f))
a, b = kosha.count(COL).count, ref.count(COL).count
print(f"{'PASS' if a==b else 'FAIL'} delete by nested filter: remaining {a}/{b}"); fails += a != b
print("schema:", kosha.get_collection(COL).payload_schema)
print("FAILURES:", fails); sys.exit(1 if fails else 0)
