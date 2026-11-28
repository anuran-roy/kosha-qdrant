"""Edge-case differential test vs qdrant-client local mode."""
import sys, random
from qdrant_client import QdrantClient, models as m
import os
kosha = QdrantClient(url=os.environ.get("KOSHA_URL", "http://localhost:8080"), api_key=os.environ.get("KOSHA_API_KEY", "sk-test"), https=False, check_compatibility=False, timeout=120)
ref = QdrantClient(":memory:")
COL = "edge"
P = {
 1: {"n": 7, "s": "7", "b": True, "tags": ["eu", "us"], "d": "2024-03-01T00:30:00+01:00", "t": "Hello, World! foo_bar"},
 2: {"n": 7.0, "s": "seven", "b": 1, "tags": ["eu"], "d": "2024-02-29T23:59:59Z", "t": "hello there world"},
 3: {"n": [1, 7], "tags": [], "d": "2024-03-01", "t": ["world peace", "x"], "maybe": None},
 4: {"n": None, "tags": [None], "d": "2024-03-01 12:00:00.5", "maybe": [None, 1], "t": "World"},
 5: {"items": [{"sku": "a", "q": 1}, {"sku": "b", "q": 9}], "obj": {"k": {"j": 3}}, "d": "not a date"},
 6: {"items": [{"sku": "b", "q": 1}], "obj": {"k": [{"j": 3}]}, "loc": {"lat": 10.0, "lon": 10.0}},
 7: {"items": {"sku": "b", "q": 9}, "loc": [{"lat": 0.0, "lon": 0.0}, {"lat": 50, "lon": 50}], "nested_arr": [[1, 2]]},
 8: {"loc": {"lat": 5.0, "lon": 5.0}, "x~num": 1, "qdrant_id": "spoof", "~id": "spoof2"},
 9: {},
 10: {"tags": ["us", "asia"], "n": 12.5, "b": False, "t": "hello world peace"},
}
for c in (kosha, ref):
    if c.collection_exists(COL): c.delete_collection(COL)
    c.create_collection(COL, vectors_config=m.VectorParams(size=2, distance=m.Distance.COSINE))
    c.upsert(COL, points=[m.PointStruct(id=i, vector=[1, i / 10], payload=p) for i, p in P.items()])
F, FC = m.Filter, m.FieldCondition
MV, MA = m.MatchValue, m.MatchAny
cases = {
 "int match 7 (not 7.0)": F(must=[FC(key="n", match=MV(value=7))]),
 "string '7' (not number)": F(must=[FC(key="s", match=MV(value="7"))]),
 "bool true (not 1)": F(must=[FC(key="b", match=MV(value=True))]),
 "match any ints": F(must=[FC(key="n", match=MA(any=[1, 12]))]),
 "except on arrays": F(must=[FC(key="tags", match=m.MatchExcept(**{"except": ["eu"]}))]),
 "except null-only": F(must=[FC(key="n", match=m.MatchExcept(**{"except": [1]}))]),
 "must_not except": F(must_not=[FC(key="tags", match=m.MatchExcept(**{"except": ["us"]}))]),
 "range n>5": F(must=[FC(key="n", range=m.Range(gt=5))]),
 "range on bools none": F(must=[FC(key="b", range=m.Range(gte=0))]),
 "datetime tz-aware gte": F(must=[FC(key="d", range=m.DatetimeRange(gte="2024-03-01T00:00:00Z"))]),
 "datetime lt naive": F(must=[FC(key="d", range=m.DatetimeRange(lt="2024-03-01T00:00:00"))]),
 "is_null maybe": F(must=[m.IsNullCondition(is_null=m.PayloadField(key="maybe"))]),
 "is_null n": F(must=[m.IsNullCondition(is_null=m.PayloadField(key="n"))]),
 "is_empty tags": F(must=[m.IsEmptyCondition(is_empty=m.PayloadField(key="tags"))]),
 "is_empty n": F(must=[m.IsEmptyCondition(is_empty=m.PayloadField(key="n"))]),
 "not is_empty items[].sku": F(must_not=[m.IsEmptyCondition(is_empty=m.PayloadField(key="items[].sku"))]),
 "strict path items.sku": F(must=[FC(key="items.sku", match=MV(value="b"))]),
 "items[].sku": F(must=[FC(key="items[].sku", match=MV(value="b"))]),
 "items[0].sku": F(must=[FC(key="items[0].sku", match=MV(value="b"))]),
 "obj.k.j": F(must=[FC(key="obj.k.j", range=m.Range(gte=3))]),
 "obj.k[].j": F(must=[FC(key="obj.k[].j", range=m.Range(gte=3))]),
 "nested sku=b,q=9": F(must=[m.NestedCondition(nested=m.Nested(key="items", filter=F(must=[FC(key="sku", match=MV(value="b")), FC(key="q", match=MV(value=9))])))]),
 "nested has_id inside": F(must=[m.NestedCondition(nested=m.Nested(key="items", filter=F(must_not=[m.HasIdCondition(has_id=[5])])))]),
 "values_count tags==0": F(must=[FC(key="tags", values_count=m.ValuesCount(lte=0))]),
 "values_count n>=2": F(must=[FC(key="n", values_count=m.ValuesCount(gte=2))]),
 "values_count missing lt 1": F(must=[FC(key="zz", values_count=m.ValuesCount(lt=1))]),
 "text hello world": F(must=[FC(key="t", match=m.MatchText(text="hello WORLD"))]),
 "text foo (underscore splits)": F(must=[FC(key="t", match=m.MatchText(text="foo"))]),
 "text_any peace hello": F(must=[FC(key="t", match=m.MatchTextAny(text_any="peace nope"))]),
 "phrase world peace": F(must=[FC(key="t", match=m.MatchPhrase(phrase="world peace"))]),
 "phrase peace world": F(must=[FC(key="t", match=m.MatchPhrase(phrase="peace world"))]),
 "prefix Hel": F(must=[FC(key="t", match=m.MatchPrefix(prefix="Hel"))]),
 "substring llo": F(must=[FC(key="t", match=m.MatchSubstring(substring="llo"))]),
 "geo radius on array": F(must=[FC(key="loc", geo_radius=m.GeoRadius(center=m.GeoPoint(lat=50, lon=50), radius=1000))]),
 "geo bbox strict": F(must=[FC(key="loc", geo_bounding_box=m.GeoBoundingBox(top_left=m.GeoPoint(lat=10, lon=0), bottom_right=m.GeoPoint(lat=0, lon=10)))]),
 "geo polygon boundary": F(must=[FC(key="loc", geo_polygon=m.GeoPolygon(exterior=m.GeoLineString(points=[m.GeoPoint(lat=0,lon=0), m.GeoPoint(lat=0,lon=10), m.GeoPoint(lat=10,lon=10), m.GeoPoint(lat=10,lon=0), m.GeoPoint(lat=0,lon=0)])))]),
 "spoof keys ignored": F(must=[FC(key="qdrant_id", match=MV(value="spoof"))]),
 "empty should": F(should=[]),
 "has_id": F(must=[m.HasIdCondition(has_id=[1, 5, 99])]),
 "nested arrays never match": F(must=[FC(key="nested_arr", match=MV(value=1))]),
}
fails = 0
for name, f in cases.items():
    want = sorted(p.id for p in ref.scroll(COL, scroll_filter=f, limit=100)[0])
    try:
        got = sorted(p.id for p in kosha.scroll(COL, scroll_filter=f, limit=100)[0])
        gc = kosha.count(COL, count_filter=f).count
        gq = sorted(p.id for p in kosha.query_points(COL, query=[1, 0.5], query_filter=f, limit=100).points)
    except Exception as e:
        got, gc, gq = f"ERR {str(e).splitlines()[-1][:100]}", -1, None
    ok = got == want and gc == len(want) and gq == want
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name:30s} ref={want} kosha={got}" + ("" if ok else f" count={gc} knn={gq}"))
print("FAILURES:", fails); sys.exit(1 if fails else 0)
