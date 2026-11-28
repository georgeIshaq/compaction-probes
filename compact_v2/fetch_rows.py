"""Fetch a few rows of a Hugging Face dataset through the datasets-server rows API.

    python3 -I fetch_rows.py <dataset> <config> <split> <offset> <length> <out.json>
"""
import json
import sys
import urllib.parse
import urllib.request

dataset, config, split, offset, length, out = sys.argv[1:7]
url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
    {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
with urllib.request.urlopen(req, timeout=120) as r:
    data = json.load(r)
json.dump(data, open(out, "w"))
print(dataset, "rows", len(data.get("rows", [])), "total", data.get("num_rows_total"))
for f in data.get("features", []):
    print("  ", f["name"], str(f["type"])[:70])
for r in data.get("rows", [])[:1]:
    for k, v in r["row"].items():
        print("     ", k, ":", repr(v)[:240])
