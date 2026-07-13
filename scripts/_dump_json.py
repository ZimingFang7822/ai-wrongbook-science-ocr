import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
data = json.load(open("data/demo/generated/routing_test/11/11_structured.json", "r", encoding="utf-8"))
for e in data:
    eid = e["element_id"]
    typ = e["type"]
    subtype = e.get("subtype", "")
    cls = e.get("metadata", {}).get("classification", "?")
    bbox = e["bbox"]
    text = e.get("ocr_text", "") or ""
    source = e.get("source", "")
    print(f"{eid:6s} [{typ:12s}] [{subtype:10s}] [{cls:8s}] [{source:15s}] text={repr(text[:150])}")
