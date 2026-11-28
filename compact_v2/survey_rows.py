"""List one line per row for pages of a Hugging Face dataset, keeping the pages on disk.

    python3 -I survey_rows.py <dataset> <config> <split> <out dir> <length> <offset> [<offset> ...]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

dataset, config, split, out_dir, length = sys.argv[1:6]
offsets = sys.argv[6:]
tag = dataset.split("/")[1]


def fetch(offset):
    path = f"{out_dir}/{tag}.{split}.{offset}.json"
    if os.path.exists(path):
        return json.load(open(path))
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.load(r)
            json.dump(data, open(path, "w"))
            return data
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            print("retry", offset, repr(e)[:80], flush=True)
            time.sleep(3 + 3 * attempt)
    return {"rows": []}


def messages_of(row):
    for key in ("messages", "trajectory"):
        m = row.get(key)
        if isinstance(m, str):
            m = json.loads(m)
        if m:
            return m
    return []


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


for off in offsets:
    for r in fetch(off).get("rows", []):
        row = r["row"]
        msgs = messages_of(row)
        chars = sum(len(text_of(m.get("content"))) for m in msgs)
        ident = row.get("instance_id") or row.get("file_path") or row.get("session_id")
        first_user = next((text_of(m.get("content")) for m in msgs if m.get("role") == "user"), row.get("prompt") or "")
        extra = row.get("resolved", row.get("num_tool_calls"))
        print(f"{r['row_idx']:6d} | {ident} | msgs {len(msgs)} | chars {chars} | {extra} | "
              + (row.get("prompt") or first_user)[:110].replace("\n", " "))
