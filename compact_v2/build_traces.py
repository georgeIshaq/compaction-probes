"""Build compact_v2/traces.json from five nebius/SWE-rebench-openhands-trajectories rows cached in hf_raw/.

    python3 -I build_traces.py <hf_raw dir> <out traces.json>

Each trace: rendered pre-compaction transcript slice, verbatim first user message, allowlists of repo paths and
identifiers taken from the whole trajectory, a file tree and file contents for simulated tool feedback.
"""
import json
import re
import sys

RAW, OUT = sys.argv[1], sys.argv[2]
DATASET = "nebius/SWE-rebench-openhands-trajectories"

# cut = index of the first trajectory message left out of the slice (an assistant message).
PICKS = [
    {"instance_id": "getsentry__responses-673", "page": 0, "cut": 54, "task_type": "python library bugfix"},
    {"instance_id": "reanahub__reana-client-701", "page": 33000, "cut": 58, "task_type": "CLI client"},
    {"instance_id": "vitalik__django-ninja-361", "page": 60000, "cut": 58, "task_type": "web API framework"},
    {"instance_id": "andialbrecht__sqlparse-231", "page": 8000, "cut": 56, "task_type": "SQL parser"},
    {"instance_id": "tophat__syrupy-621", "page": 47000, "cut": 52, "task_type": "pytest plugin / test tooling"},
]
CAP_TEXT, CAP_LAST_TEXT, CAP_THINK, CAP_LAST_THINK, CAP_CMD, CAP_RESULT = 60, 300, 110, 600, 90, 45
FOOTER = re.compile(r"\n?\[The command completed with exit code.*", re.S)
PATH_EXT = r"(?:py|md|rst|txt|ini|cfg|toml|yml|yaml|json|sh|ambr|raw|sql|html|lock|in)"


def clip(s, n):
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[:n].rstrip() + " [...]"


def render(traj, cut, root):
    def rel(s):
        return s.replace(root + "/", "").replace(root, ".")

    first = traj[1]["content"]
    issue = first[first.index("<issue_description>") + 19:first.index("</issue_description>")].strip()
    lines = [f"User: I've uploaded a python code repository. Consider the following issue description:\n\n{clip(issue, 520)}"
             "\n\nCan you help me implement the necessary changes to the repository so that the requirements specified "
             "in the issue description are met? The tests are already taken care of; make the minimal changes to "
             "non-test files."]
    turns = 0
    last_assistant = max(i for i in range(2, cut) if traj[i]["role"] == "assistant")
    thinks = [i for i in range(2, cut) if any(tc["function"]["name"] == "think" for tc in traj[i].get("tool_calls") or [])]
    for i in range(2, cut):
        m = traj[i]
        if m["role"] == "assistant":
            turns += 1
            text = re.sub(r"#+ *Phase[^\n]*\n", "", m["content"] or "")
            parts = []
            if text.strip():
                parts.append(clip(rel(text), CAP_LAST_TEXT if i == last_assistant else CAP_TEXT))
            for tc in m.get("tool_calls") or []:
                a = json.loads(tc["function"]["arguments"])
                name = tc["function"]["name"]
                if name == "think":
                    parts.append("(thinking) " + clip(rel(a["thought"]), CAP_LAST_THINK if i == thinks[-1] else CAP_THINK))
                elif name == "execute_bash":
                    cmd = re.sub(r"^cd \S+ && ", "", a["command"])
                    parts.append("[bash] " + clip(rel(cmd), CAP_CMD))
                elif name == "str_replace_editor":
                    p = rel(a["path"])
                    if a["command"] == "view":
                        rng = a.get("view_range")
                        parts.append(f"[read_file] {p}" + (f" lines {rng[0]}-{rng[1]}" if rng else ""))
                    elif a["command"] == "create":
                        parts.append(f"[write_file] {p} ({len(a.get('file_text', ''))} chars)")
                    else:
                        parts.append(f"[edit_file] {p}")
                else:
                    parts.append(f"[{name}]")
            lines.append("Assistant: " + " ".join(parts))
        elif m["role"] == "tool":
            body = FOOTER.sub("", m["content"] or "")
            if body.strip() in ("Your thought has been logged.", ""):
                continue
            body = re.sub(r"Here's the (result of running `cat -n` on|files and directories up to 2 levels deep in) \S+"
                          r"(, excluding hidden items)?:\n", "", body)
            lines.append("Result: " + clip(rel(body), CAP_RESULT))
    return "\n\n".join(lines), turns


def describe_next(traj, cut, root):
    m = traj[cut]
    tc = (m.get("tool_calls") or [{}])[0]
    a = json.loads(tc["function"]["arguments"]) if tc else {}
    return {"text": (m["content"] or "")[:400], "tool": tc.get("function", {}).get("name"),
            "command": a.get("command"), "path": (a.get("path") or "").replace(root + "/", "")}


def collect(traj, cut, root, patch):
    text_all = "\n".join((m["content"] or "") + json.dumps(m.get("tool_calls") or "") for m in traj[1:])
    paths = set()
    for mt in re.finditer(re.escape(root) + r"/([\w./\-]+)", text_all):
        paths.add(mt.group(1).rstrip("./"))
    for mt in re.finditer(r"diff --git a/(\S+) b/", patch or ""):
        paths.add(mt.group(1))
    top = {p.split("/")[0] for p in paths}
    for mt in re.finditer(r"(?<![\w/.\-])(?:\./|[ab]/)?((?:[\w\-]+/)+[\w.\-]+\." + PATH_EXT + r")\b",
                          text_all.replace(root, "")):
        if mt.group(1).split("/")[0] in top:
            paths.add(mt.group(1))
    paths = {p for p in paths if p and "site-packages" not in p}
    idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text_all))

    created_after, contents, tree = set(), {}, set()
    pytest_tail = ""
    for i, m in enumerate(traj):
        for tc in m.get("tool_calls") or []:
            a = json.loads(tc["function"]["arguments"])
            name = tc["function"]["name"]
            res = FOOTER.sub("", traj[i + 1]["content"] or "") if i + 1 < len(traj) else ""
            if name == "str_replace_editor":
                p = a["path"].replace(root + "/", "")
                if a["command"] == "create" and i >= cut:
                    created_after.add(p)
                if a["command"] == "view" and "result of running `cat -n`" in res and i < cut:
                    body = res.split("\n", 1)[1] if "\n" in res else res
                    if len(body) > len(contents.get(p, "")):
                        contents[p] = body[:2500]
                if a["command"] == "view" and "files and directories" in res:
                    for mt in re.finditer(re.escape(root) + r"/([\w./\-]+)", res):
                        tree.add(mt.group(1))
            if name == "execute_bash" and "pytest" in a.get("command", "") and i < cut and "passed" in res:
                tails = re.findall(r"=+ ([^=\n]*passed[^=\n]*) =+", res)
                pytest_tail = tails[-1] if tails else pytest_tail
    tree = sorted(t for t in tree if t.rstrip("/") not in created_after)
    return sorted(paths), sorted(idents), tree, contents, pytest_tail


traces = []
for k, pick in enumerate(PICKS):
    page = json.load(open(f"{RAW}/SWE-rebench-openhands-trajectories.train.{pick['page']}.json"))
    hit = next(r for r in page["rows"] if r["row"]["instance_id"] == pick["instance_id"])
    row, traj = hit["row"], hit["row"]["trajectory"]
    root = re.search(r"<uploaded_files>\s*(\S+)\s*</uploaded_files>", traj[1]["content"]).group(1)
    assert traj[pick["cut"]]["role"] == "assistant"
    transcript, turns = render(traj, pick["cut"], root)
    paths, idents, tree, contents, pytest_tail = collect(traj, pick["cut"], root, row.get("model_patch"))
    traces.append({
        "id": k, "dataset": DATASET, "row_idx": hit["row_idx"], "instance_id": row["instance_id"],
        "repo": row["repo"], "task_type": pick["task_type"], "resolved": row["resolved"],
        "cut_message_index": pick["cut"], "assistant_turns_in_slice": turns, "repo_root_in_source": root,
        "initial_user_task": traj[1]["content"], "transcript": transcript,
        "next_real_action": describe_next(traj, pick["cut"], root),
        "allow_paths": paths, "allow_idents": idents, "tree": tree, "file_contents": contents,
        "pytest_tail": pytest_tail,
    })
    print(k, row["instance_id"], "turns", turns, "transcript chars", len(transcript), "paths", len(paths),
          "idents", len(idents), "tree", len(tree), "contents", len(contents), "next", traces[-1]["next_real_action"]["tool"],
          traces[-1]["next_real_action"]["command"], traces[-1]["next_real_action"]["path"])
json.dump(traces, open(OUT, "w"), indent=1)
