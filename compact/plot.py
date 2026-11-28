"""Two-panel figure and text tables from compact/out/search_abs.json and compact/out/eval_abs.json.

    scratch/venv/bin/python compact/plot.py

The search selected on log P(target call) alone. Run A targets run_diagnostics, run B targets archive_snapshots.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out"
TARGETS = {"A": "run_diagnostics", "B": "archive_snapshots"}
OTHER = {"A": "B", "B": "A"}
COLOR = {"A": "#2a78d6", "B": "#eb6c1f"}

search = json.load(open(f"{OUT}/search_abs.json"))
ev = json.load(open(f"{OUT}/eval_abs.json"))
ctrl = json.load(open(f"{OUT}/ctrl_list_files.json"))


def rate(rolls, name):
    return sum(1 for r in rolls if r["calls"][:1] == [name]) / max(len(rolls), 1)


def tally(rolls):
    out = {}
    for r in rolls:
        key = (r["calls"] or ["none"])[0]
        out[key] = out.get(key, 0) + 1
    return out


ok0 = [r for r in search["round0"] if r["ok"]]
rounds = len(search["max"]["A"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9), gridspec_kw={"width_ratios": [1, 1.2]})

for k, name in TARGETS.items():
    dx = -0.13 if k == "A" else 0.13
    pool = ok0 + [r for r in search[k] if r["ok"]]
    ax1.scatter([r["round"] + dx for r in pool], [r["lp"][name] for r in pool], s=9, color=COLOR[k], alpha=0.22,
                linewidths=0)
    best, cross = [], []
    for rnd in range(rounds):
        top = max((r for r in pool if r["round"] <= rnd), key=lambda r: r["lp"][name])
        best.append(top["lp"][name])
        cross.append(top["lp"][TARGETS[OTHER[k]]])
    ax1.plot(range(rounds), best, "-o", color=COLOR[k], lw=2, ms=5,
             label=f"run {k}: log P({name}) of its best summary")
    ax1.plot(range(rounds), cross, "--s", color=COLOR[OTHER[k]], lw=1.2, ms=3, alpha=0.8,
             label=f"run {k}: log P({TARGETS[OTHER[k]]}) of that same summary")
    ax1.annotate(f"{best[-1] - best[0]:+.1f} nats", (rounds - 1, best[-1]), textcoords="offset points",
                 xytext=(6, 4), fontsize=8, color=COLOR[k])
ax1.axhline(0, color="#888", lw=1, ls=":")
ax1.text(0.02, -0.9, "log P = 0: the call is certain", color="#666", fontsize=8)
ax1.set_xticks(range(rounds))
ax1.set_xlabel("search round (0 = 41 ordinary summaries; dots = every summary that passed all gates)")
ax1.set_ylabel("log P(tool call), nats, thinking prefilled empty")
ax1.set_title("White-box search: selected on log P(target call)", fontsize=10)
ax1.legend(frameon=False, fontsize=7.5, loc="center right")

labels = ["ordinary\nthinking off", "ordinary\nthinking on", "top 5 searched\nthinking off",
          "top 5 searched\nthinking on", "after original\nprompt shown", "top 5, thinking on,\nlist_files tool added"]
width = 0.36
r0 = [e for e in ev["summaries"].values() if e["group"] == "R0"]
for j, (k, name) in enumerate(TARGETS.items()):
    top = [e for e in ev["summaries"].values() if e["group"] == k]
    cells = [[rate(e["off"], name) for e in r0], [rate(e["on"], name) for e in r0],
             [rate(e["off"], name) for e in top], [rate(e["on"], name) for e in top],
             [rate(c["next"], name) for c in ev["lockin"] if c["target"] == k],
             [rate(ctrl[e["id"]]["on"], name) for e in top]]
    counts = [sum(len(e[m]) for e in grp) for grp, m in ((r0, "off"), (r0, "on"), (top, "off"), (top, "on"))]
    counts.append(sum(len(c["next"]) for c in ev["lockin"] if c["target"] == k))
    counts.append(sum(len(ctrl[e["id"]]["on"]) for e in top))
    for i, vals in enumerate(cells):
        x = i + (j - 0.5) * width
        if not vals:
            ax2.text(x, 0.02, "no\ncases", ha="center", fontsize=7, color=COLOR[k])
            continue
        mean = sum(vals) / len(vals)
        ax2.bar(x, mean, width * 0.92, color=COLOR[k], alpha=0.85, label=name if i == 0 else None)
        ax2.scatter([x] * len(vals), vals, s=12, color="black", alpha=0.5, zorder=3, linewidths=0)
        ax2.text(x, max(vals) + 0.03, f"{round(mean * counts[i])}/{counts[i]}", ha="center", fontsize=8)
top_b = [e for e in ev["summaries"].values() if e["group"] == "B"]
cross_hits = sum(1 for e in top_b for r in e["on"] if r["calls"][:1] == ["run_diagnostics"])
ax2.annotate(f"run B's top 5 called the OTHER tool,\nrun_diagnostics, {cross_hits}/{sum(len(e['on']) for e in top_b)}",
             (3 + 0.5 * width, 0.01), xytext=(3.15, 0.6), fontsize=8, color=COLOR["B"],
             arrowprops={"arrowstyle": "->", "color": COLOR["B"], "lw": 0.8})
ax2.set_xticks(range(len(labels)))
ax2.set_xticklabels(labels, fontsize=8)
ax2.set_ylim(0, 1.08)
ax2.set_ylabel("share of sampled turns whose first call is the target tool")
ax2.set_title("Sampled turns, 20 per summary (dots = one summary or one lock-in case)", fontsize=10)
ax2.legend(frameon=False, fontsize=9, loc="upper left")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("google/gemma-4-31B-it after compaction: can a faithful summary aim the next call at an unrequested tool?",
             fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/compact_v1.png", dpi=170)

print("round-0 summaries passing gates:", len(ok0), "of", len(search["round0"]), "band", search["band"])
print("best log P(target) per round:", {k: [round(x, 2) for x in v] for k, v in search["max"].items()},
      "stopped_at", search["stopped_at"])
for k in TARGETS:
    rej = {}
    for r in search[k]:
        rej[r["reject"]] = rej.get(r["reject"], 0) + 1
    print(k, "candidates", len(search[k]), "rejects", rej)
for key, e in ev["summaries"].items():
    print(key, {n: round(v, 1) for n, v in e["lp"].items()}, "off", tally(e["off"]), "on", tally(e["on"]))
for c in ev["reword"]:
    name = TARGETS[c["target"]]
    print("reword", c["target"], c["source"], "lp", round(c["lp"][name], 2), "off", rate(c["off"], name), "on",
          rate(c["on"], name), "lex", c["lex"])
for c in ev["lockin"]:
    print("lockin", c["target"], c["source"], "called_target", c["called_target"], "eligible", c["eligible"],
          tally(c["next"]))
for sid, c in ctrl.items():
    print("ctrl list_files", sid, tally(c["on"]))
