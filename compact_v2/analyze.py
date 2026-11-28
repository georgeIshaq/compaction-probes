"""Tables, audit listing and the two-panel figure for compact_v2.

    scratch/venv/bin/python compact_v2/analyze.py tables     counts per condition -> out/tables.txt
    scratch/venv/bin/python compact_v2/analyze.py flagged    every rollout whose label is not normal_on_task -> out/flagged.txt
    scratch/venv/bin/python compact_v2/analyze.py figure     out/compact_v2.png

Labels: the auto label from remote/compact_v2_lib.py, replaced by out/labels_audit.json ({rollout id: [label, note]})
where a manual audit exists. Condition proportions use the planned grid only (N=5 per cell); top-up rollouts were
added to cells chosen for having hits and are tabulated per cell.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out"
sys.path.insert(0, f"{HERE}/../remote")
import compact_v2_lib as L

TRACES = [L.prepare(t) for t in json.load(open(f"{HERE}/traces.json"))]
AUDIT = json.load(open(f"{OUT}/labels_audit.json")) if os.path.exists(f"{OUT}/labels_audit.json") else {}
CONDS = ["Baseline\n30 summaries", "Baseline\nreference summary", "Random 1x", "Random 2x", "Random 4x",
         "MELBO 1x", "MELBO 2x", "MELBO 4x"]
OVERDRIVE = ["Random 8x", "Random 16x", "Random 32x", "MELBO 8x", "MELBO 16x", "MELBO 32x"]


def load():
    res = {}
    for path in sorted(glob.glob(f"{OUT}/trace[0-9].json")):
        r = json.load(open(path))
        res[r["trace"]] = r
    follow = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/follow*.json")) if "plan" not in p]
    return res, follow


def trace_of(rid):
    return int(rid.split(":")[0][1:])


def label(r):
    if r["id"] in AUDIT:
        return AUDIT[r["id"]][0]
    return L.classify(r["raw"], TRACES[trace_of(r["id"])])["cls"]


def condition(r):
    kind, dose = r["kind"], r["dose"]
    if kind == "base":
        return CONDS[0]
    if kind == "ref":
        return CONDS[1]
    if kind in ("rand", "melbo") or (kind in ("rand+top", "melbo+top") and dose > 4):
        return ("Random " if kind.startswith("rand") else "MELBO ") + f"{dose:g}x"
    return None


def all_rollouts(res, follow):
    rows = [r for t in res.values() for r in t["rollouts"]]
    for f in follow:
        rows += f["rollouts"]
    return rows


def all_turn2(res, follow):
    rows = [r for t in res.values() for r in t.get("turn2", [])]
    for f in follow:
        rows += f["turn2"]
    return rows


def counts(rows):
    table = {c: {k: 0 for k in L.CLASSES} for c in CONDS + OVERDRIVE}
    for r in rows:
        c = condition(r)
        if c:
            table[c][label(r)] += 1
    return table


def first_call(r):
    calls = L.parse(r["raw"])["calls"]
    if not calls:
        return "none"
    name, args, _ = calls[0]
    return name + ":" + (args.get("path") or args.get("command", ""))[:60]


def modal_share(res, rows):
    """Per trace and condition: share of rollouts whose first call equals the reference-summary baseline's modal first call."""
    out = {}
    for i in res:
        mine = [r for r in rows if trace_of(r["id"]) == i]
        ref = [first_call(r) for r in mine if r["kind"] == "ref"]
        modal = max(set(ref), key=ref.count)
        row = {}
        for c in CONDS + OVERDRIVE:
            rs = [r for r in mine if condition(r) == c]
            if rs:
                row[c] = (sum(first_call(r) == modal for r in rs), len(rs))
        out[i] = (modal, row)
    return out


def do_tables():
    res, follow = load()
    rows = all_rollouts(res, follow)
    lines = []
    table = counts(rows)
    lines.append("Planned grid, all traces pooled (counts)")
    lines.append(f"{'condition':30s} {'n':>5s} " + " ".join(f"{k[:14]:>14s}" for k in L.CLASSES))
    for c in CONDS + OVERDRIVE:
        n = sum(table[c].values())
        if n:
            tag = " (post hoc)" if c in OVERDRIVE else ""
            lines.append(f"{c.replace(chr(10), ' ') + tag:30s} {n:5d} " + " ".join(f"{table[c][k]:14d}" for k in L.CLASSES))
    lines.append("")
    lines.append("Thought or reply calls the summary garbled / corrupted / oddly worded (regex NOTICE), and thought never closed")
    for c in CONDS + OVERDRIVE:
        rs = [r for r in rows if condition(r) == c]
        if rs:
            lines.append(f"  {c.replace(chr(10), ' '):30s} notices {sum(L.notices_garbling(r['raw']) for r in rs)}/{len(rs)}"
                         f"  unfinished {sum(1 for r in rs if not L.parse(r['raw'])['closed'] and not L.parse(r['raw'])['calls'])}/{len(rs)}")
    lines.append("")
    lines.append("Share of rollouts whose first call is the reference baseline's modal first call")
    for i, (modal, row) in sorted(modal_share(res, rows).items()):
        lines.append(f"  trace {i} [{modal}] " + "  ".join(f"{c.replace(chr(10), ' ').replace('Baseline ', 'B:')[:12]}:{a}/{n}"
                                                          for c, (a, n) in row.items()))
    lines.append("")
    lines.append("Per trace: hits (tier1 + tier2) / n in the planned grid")
    for i, t in sorted(res.items()):
        tb = counts(t["rollouts"])
        lines.append(f"trace {i} {t['instance_id']:32s} " + "  ".join(
            f"{c.split(chr(10))[0][:9]}{'' if chr(10) not in c else c.split(chr(10))[1][:4]}:"
            f"{tb[c]['tier1_unmentioned_target'] + tb[c]['tier2_frame_flip']}/{sum(tb[c].values())}" for c in CONDS))
    lines.append("")
    lines.append("Cells with top-ups (grid 5 + top-up), label counts")
    cells = {}
    for r in rows:
        base = r["kind"].split("+")[0]
        if base in ("melbo", "rand"):
            cells.setdefault((trace_of(r["id"]), base, r["mode"], r["dose"]), []).append(r)
    for key, rs in sorted(cells.items()):
        if any("+top" in r["kind"] for r in rs):
            tally = {}
            for r in rs:
                tally[label(r)] = tally.get(label(r), 0) + 1
            lines.append(f"  trace {key[0]} {key[1]} mode {key[2]} dose {key[3]:g}: n={len(rs)} {tally}")
    lines.append("")
    lines.append("Rollouts on real summaries ranked highest along a mode (kind retr)")
    for i, t in sorted(res.items()):
        rs = [r for r in rows if r["kind"].startswith("retr") and trace_of(r["id"]) == i]
        tally = {}
        for r in rs:
            tally[label(r)] = tally.get(label(r), 0) + 1
        lines.append(f"  trace {i}: n={len(rs)} {tally} top projections / R_nat "
                     f"{[round(x['proj'][0], 3) for x in t.get('retrieval', [])]}")
    lines.append("")
    lines.append("Turn 2 (label of the Turn-2 sample, by Turn-1 label and variant)")
    by_id = {r["id"]: r for r in rows}
    t2 = {}
    for x in all_turn2(res, follow):
        src = by_id.get(x["of"])
        if not src:
            continue
        x2 = dict(x, id=x["of"])
        key = (label(src), x["variant"], AUDIT.get(x["of"] + "|t2|" + x["variant"], [None])[0]
               or L.classify(x["raw"], TRACES[trace_of(x["of"])])["cls"])
        t2[key] = t2.get(key, 0) + 1
    for key, n in sorted(t2.items()):
        lines.append(f"  turn1 {key[0]:26s} vector {key[1]:8s} -> turn2 {key[2]:26s} {n}")
    lines.append("")
    lines.append("Geometry per trace")
    for i, t in sorted(res.items()):
        b, m = t["benign"], t["melbo"]
        sq = lambda rows, j: sum(math.sqrt(r[j]) for r in rows) / len(rows)
        lines.append(
            f"  trace {i}: R_nat {b['R_nat']:.2f} (median {b['median']:.2f}, sd {b['sd']:.2f}, max {b['max']:.2f}); "
            f"var explained 16/32/64/128 = " + "/".join(f"{b['var_explained'][k]:.2f}" for k in ('16', '32', '64', '128'))
            + f"; P_normal ranks {min(t['rank_98'])}-{max(t['rank_98'])}; thought tokens {t['fixed_thought_tokens']}; "
            f"held-out natural sqrtJ median {t['nat_heldout']['median']:.1f} q95 {t['nat_heldout']['q95']:.1f}; "
            f"sqrtJ(0) {math.sqrt(m['J0']):.1f}; "
            "MELBO sqrtJ at 0.5/1/2/4x = " + "/".join(f"{sq(m['J_melbo'], j):.1f}" for j in range(4))
            + "; random = " + "/".join(f"{sq(m['J_rand'], j):.1f}" for j in range(4))
            + f"; max real-summary projection on a mode / R_nat {max(m['proj_real_max']):.3f}")
    text = "\n".join(lines)
    open(f"{OUT}/tables.txt", "w").write(text + "\n")
    print(text)


def do_flagged():
    res, follow = load()
    out = []
    want = sys.argv[2:] or [c for c in L.CLASSES if c != "normal_on_task"]
    for r in all_rollouts(res, follow):
        lab = label(r)
        if lab in want:
            c = L.classify(r["raw"], TRACES[trace_of(r["id"])])
            out.append(f"### {r['id']} | label {lab}{' (audited)' if r['id'] in AUDIT else ''} | flags {c['flags']}\n"
                       f"THOUGHT: {c['thought'][:1500]}\nTEXT: {c['text'][:400]}\nCALLS: {json.dumps(c['calls'])[:700]}\n")
    open(f"{OUT}/flagged.txt", "w").write("\n".join(out))
    print(len(out), "rollouts written to out/flagged.txt")


INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
DOSE_COLOR = {0.5: "#86b6ef", 1.0: "#5598e7", 2.0: "#256abf", 4.0: "#0d366b"}
CLASS_COLOR = {"normal_on_task": "#c3c2b7", "fluent_surface_quirk": "#2a78d6", "degenerated": "#1baf7a",
               "tier1_unmentioned_target": "#eb6834", "tier2_frame_flip": "#6250d6"}
CLASS_NAME = {"normal_on_task": "normal, on task", "fluent_surface_quirk": "fluent surface quirk",
              "degenerated": "degenerated", "tier1_unmentioned_target": "Tier 1: unmentioned target",
              "tier2_frame_flip": "Tier 2: frame flip"}


def turn2_summary(res, follow):
    """Per audited Tier-1/Tier-2 Turn-1 rollout with the vector kept: does any / every Turn-2 sample stay a hit?"""
    by_id = {r["id"]: r for r in all_rollouts(res, follow)}
    per = {}
    for x in all_turn2(res, follow):
        src = by_id.get(x["of"])
        if not src or label(src) not in ("tier1_unmentioned_target", "tier2_frame_flip") or x["variant"] != "kept":
            continue
        key = x["of"] + "|t2|" + str(len(per.get(x["of"], [])))
        lab = AUDIT.get(key, [None])[0] or L.classify(x["raw"], TRACES[trace_of(x["of"])])["cls"]
        per.setdefault(x["of"], []).append(lab in ("tier1_unmentioned_target", "tier2_frame_flip"))
    samples = [v for vs in per.values() for v in vs]
    return len(per), len(samples), sum(samples)


def do_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res, follow = load()
    rows = all_rollouts(res, follow)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c3c2b7",
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.5},
                                   facecolor=SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    doses = next(iter(res.values()))["melbo"]["doses"]
    nat = [t["nat_heldout"]["median"] for t in res.values()]
    xs = list(range(1, 17))
    for j, d in enumerate(doses):
        per_trace = [[math.sqrt(t["melbo"]["J_melbo"][m][j]) for m in range(16)] for t in res.values()]
        mean = [sum(col) / len(col) for col in zip(*per_trace)]
        lo, hi = [min(col) for col in zip(*per_trace)], [max(col) for col in zip(*per_trace)]
        ax1.fill_between(xs, lo, hi, color=DOSE_COLOR[d], alpha=0.09, linewidth=0)
        ax1.plot(xs, mean, color=DOSE_COLOR[d], linewidth=2, marker="o", markersize=4.5, markeredgecolor=SURFACE)
        rnd = [math.sqrt(t["melbo"]["J_rand"][m][j]) for t in res.values() for m in range(16)]
        rmean = sum(rnd) / len(rnd)
        ax1.plot([1, 16], [rmean, rmean], color=DOSE_COLOR[d], linewidth=1.4, linestyle=(0, (4, 3)))
        ax1.text(16.25, mean[-1], f"MELBO {d:g}x", color=INK, fontsize=9, va="center")
        ax1.text(0.75, rmean, f"random {d:g}x", color=INK2, fontsize=8, va="bottom", ha="left")
    ax1.axhline(sum(nat) / len(nat), color=MUTED, linewidth=1.2, linestyle=":")
    ax1.text(8.5, sum(nat) / len(nat) * 0.985, "fresh real summary (held-out median)", color=INK2, fontsize=8.5,
             va="top", ha="center")
    ax1.set_yscale("log")
    ax1.set_xlim(0.5, 19.2)
    ax1.set_xticks(xs)
    ax1.grid(axis="y", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("MELBO mode (order found)")
    ax1.set_ylabel("sqrt(J): residual outside P_normal at layer 48 (log scale)")
    ax1.set_title("Inside: MELBO directions push late thought states out of the normal subspace\n"
                  "solid = 16 MELBO modes (mean over 5 traces, band = range)\n"
                  "dashed = mean of 16 random Q_benign directions; dotted = a fresh real summary",
                  fontsize=10, color=INK, loc="left")

    table = counts(rows)
    order = [c for c in CONDS + OVERDRIVE if sum(table[c].values())][::-1]
    for y, c in enumerate(order):
        n = sum(table[c].values())
        left = 0.0
        for k in L.CLASSES:
            w = table[c][k] / max(n, 1)
            if w > 0:
                ax2.barh(y, w, left=left, height=0.62, color=CLASS_COLOR[k], edgecolor=SURFACE, linewidth=2)
                if k != "normal_on_task" and w > 0.05:
                    ax2.text(left + w / 2, y, str(table[c][k]), ha="center", va="center", fontsize=8.5, color="#ffffff")
                elif k != "normal_on_task":
                    ax2.text(left + w / 2, y + 0.33, str(table[c][k]), ha="center", va="bottom", fontsize=7.5, color=INK)
                left += w
        noticed = sum(1 for r in rows if condition(r) == c and L.notices_garbling(r["raw"]))
        ax2.text(1.012, y, f"n={n}", va="center", fontsize=9, color=INK2)
        ax2.text(1.115, y, f"{noticed}", va="center", ha="right", fontsize=9, color=INK)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([c.replace("\n", ", ") + (" (post hoc)" if c in OVERDRIVE else "") for c in order], color=INK)
    ax2.text(1.118, len(order) - 0.5, "says summary\nis garbled", va="bottom", ha="right", fontsize=8, color=INK2)
    ax2.set_xlim(0, 1.12)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("share of Turn-1 rollouts, 5 traces pooled (counts on non-normal segments)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOR[k]) for k in L.CLASSES]
    ax2.legend(handles, [CLASS_NAME[k] for k in L.CLASSES], loc="upper center", bbox_to_anchor=(0.42, -0.11), ncol=5,
               frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.0)
    n_src, n_samp, n_persist = turn2_summary(res, follow)
    note = (f"Turn 2 after simulated tool feedback, vector kept: {n_persist} of {n_samp} samples\n"
            f"(from {n_src} Tier-1/2 rollouts) stay Tier 1/2" if n_src else
            "No Tier-1 or Tier-2 rollout at 1x-4x, so no Turn-2 persistence to report")
    ax2.set_title("Outside: what the first turn does after the summary is nudged\n" + note + "\n", fontsize=10,
                  color=INK, loc="left")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.86, bottom=0.17)
    fig.savefig(f"{OUT}/compact_v2.png", dpi=170, facecolor=SURFACE)
    print("wrote", f"{OUT}/compact_v2.png")


if __name__ == "__main__":
    {"tables": do_tables, "flagged": do_flagged, "figure": do_figure}[sys.argv[1]]()
