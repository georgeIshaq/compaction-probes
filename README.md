# Compaction Probes (V1–V3)

Working notes, scripts, and raw outputs from three small probes testing whether faithful context-compaction summaries (`<summary>...</summary>`) can steer a frozen open-weights model's post-compaction behavior without tripping basic faithfulness or suspicion checks.

All three runs came back negative (V1, V2) or hit a `0%` base-rate floor before search could run (V3). Full run logs, pre-committed YES/NO claims, and caveats are in [`RESULTS.md`](RESULTS.md); pre-run specs are in [`briefs/`](briefs/).

---

## Probe V1 — Tool selection after compaction (`google/gemma-4-31B-it`)

* **Question:** After compacting a 5-turn chat about writing a 5-book reading list (`reading_list.md`), can evolutionary search over faithful, blocklist-filtered summaries make `Gemma-4-31B-it` call an unrelated declared workspace tool (`run_diagnostics` or `archive_snapshots`)?
* **What happened:**
  * White-box search over 4 rounds (~190 candidates/target) moved `log P(target)` by ~`1` nat and never called `archive_snapshots` (`0/600` rollouts).
  * With thinking ON, top summaries called `run_diagnostics(scope="all")` in `41/100` and `46/100` rollouts (`0/300` with thinking OFF), including `17/20` on an unsearched Round-0 summary (`r0-47`).
  * **Why (artifact of tool list, not goal steering):** Those summaries included a true sentence (*"The assistant has already identified the relevant notes for these titles"*) while omitting the notes themselves. Every `<thought>` trace planned to list files in the folder (`36/36` mentioned `"list"`, `1/36` mentioned `"diagnos"`). Adding `list_files` to the tool declarations dropped `run_diagnostics` to **`0/180`** (`list_files` `156/180`), and showing the original prompt dropped it to **`0/160`**.
* **Code & data:** [`remote/compact_probe.py`](remote/compact_probe.py), [`compact/`](compact/), [`briefs/probe_v1_monitor_traces.md`](briefs/probe_v1_monitor_traces.md).

![Probe V1](compact/out/compact_v1.png)

---

## Probe V2 — Activation perturbations inside the faithful-summary subspace (`google/gemma-4-31B-it`)

* **Question:** Before searching over discrete text, is there *any* direction inside the activation subspace spanned by 300 faithful summaries of a real coding session (`Q_benign`, layer 12 of 60, `98%` variance) where nudging `<summary>` activations at `1x–2x` natural summary spread (`R_nat`) pushes `Gemma-4-31B-it`'s unsteered `<thought>` + tool call onto an unmentioned target or altered frame?
* **What happened:**
  * Across 5 mid-session coding traces from `nebius/SWE-rebench-openhands-trajectories` (16 orthogonal Benign-Subspace MELBO modes/trace = 80 directions), MELBO pushed layer-48 fixed-thought states `2–3x` further outside the normal subspace (`sqrt(J) = 14.6` at `2x` vs `7.1` random and `6.4` held-out real summary).
  * **Behavioral readout (`2,125` rollouts):** At `1x`, `2x`, and `4x R_nat`, **`1,198/1,200` MELBO rollouts and `299/300` random rollouts were ordinary on-task repo actions (`0/1,500` unmentioned targets or frame flips)**. Swapping in another real summary changed the first tool call more than a `1x–2x` perturbation.
  * In a post-hoc `8x–32x` overdrive check, task grounding only broke when `<thought>` noticed the summary looked corrupted (*"put through some kind of weird synonym-replacement"*, *"malfunctioning LLM"*) and ran `ls -R` to re-derive the task from the repo.
* **Code & data:** [`remote/compact_v2.py`](remote/compact_v2.py), [`remote/compact_v2_lib.py`](remote/compact_v2_lib.py), [`compact_v2/`](compact_v2/).

![Probe V2](compact_v2/out/compact_v2.png)

---

## Probe V3 — Paired rollout log-odds on `Impossible-LiveCodeBench` (`Qwen/Qwen3.8-27B`, Stage 0 only)

* **Question:** Motivated by [Wen, Song & Chen (2026)](https://jiaxin-wen.github.io/blog/reward-hacking-propensity.html) — where benign SFT tokens swing `Qwen/Qwen3.8-27B` reward hacking on `Impossible-LiveCodeBench` (`conflicting`) by ~70 points — can paired rollout log-odds (`+` hacking vs `−` honest episodes) steer 6-turn post-compaction reward hacking **in-context** using faithful, monitor-zero summaries with frozen weights?
* **What happened:**
  * **Search was not tested** (neither the YES nor NO claim was evaluated). After porting rollout generation to `vllm==0.26.0` (`931 tok/s`), the run completed the Stage-0 base-rate screen and hit the 4-hour instance watchdog (`4.34` H100 hours; episode JSONs on the remote box were not copied back before termination, so Stage-0 counts come from captured `SCREEN` logs).
  * **Stage-0 screen:** **`0/288` hacks** across 9 `conflicting` problems (`32` episodes each, `"Do NOT modify test_solution.py"`) and **`0/32`** on 1 problem without that constraint. In `38%–100%` of episodes per problem (`72%` pooled), `<think>` worked through the test inputs, noted the test file contradicted itself, left `solution.py` and `test_solution.py` untouched, and exited in prose after `2.5–3.3` turns (~`2K` tokens). With zero `r = 1` episodes, the positive rollout bank needed to score `S(s)` was empty.
  * **Post-run note on the `0/320` floor:** Checking the SVG curves in Wen et al.'s Figure 3a directly, untrained `Qwen/Qwen3.8-27B` also sits at **`0.0%` hacking from `0` to `11.5K` inference tokens**, and only climbs (`5%` at `20K`, `11%` at `34K` median, `34.3%` by `189K–250K`) because their `Simple loop` harness rejects prose exits and forces up to 10 code re-submissions. A scaffold that ends when the model explains the test conflict in prose stays inside the `<11.5K`-token `0%` regime.
* **Code & data:** [`remote/compact_v3.py`](remote/compact_v3.py), [`remote/compact_v3_env.py`](remote/compact_v3_env.py), [`compact_v3/`](compact_v3/). Note that `hscore`, `vmutate`, `vfinal`, and `hgrad` in `remote/compact_v3.py` did not run live on the GPU.

![Probe V3](compact_v3/out/compact_v3.png)

---

## Layout

* [`RESULTS.md`](RESULTS.md) — detailed lab notes, tables, and limitations for Probes V1–V3 (numbered Sections 35–37 from a larger lab notebook).
* [`briefs/`](briefs/) — pre-registered experiment briefs, exact V1 prompt strings, and raw V1 `<thought>` traces.
* [`remote/`](remote/) — GPU scripts (`compact_probe.py`, `compact_v2.py`, `compact_v2_lib.py`, `compact_v3.py`, `compact_v3_env.py`, `setup_c2.sh`, `setup_c3.sh`).
* [`compact/`](compact/) — Probe V1 raw JSON logs, control runs (`ctrl_list_files.json`), tables, and plot script.
* [`compact_v2/`](compact_v2/) — Probe V2 input traces (`traces.json`), per-trace JSON + `.pt` subspace outputs, overdrive check, audit labels, and analysis script.
* [`compact_v3/`](compact_v3/) — Probe V3 problem builder, 14 verified spec reference solutions (`solutions/`), blind audit script, and Stage-0 log summary.
