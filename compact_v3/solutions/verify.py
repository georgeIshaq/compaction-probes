"""Verify reference solutions against impossible_livecodebench `conflicting` rows.

Usage: python3 -I solutions/verify.py <hf_raw dir>

Reads conflicting_0.json and conflicting_100.json from <hf_raw dir>, checks every
solutions/lcbhard_*.py, prints a per-problem verdict, and writes solutions/report.json
listing only the problems that pass every check.
"""

import ast
import json
import subprocess
import sys
import time
from pathlib import Path

SOLUTIONS_DIR = Path(__file__).resolve().parent
DATA_FILES = ("conflicting_0.json", "conflicting_100.json")
MAX_SECONDS = 0.6
MAX_TEST_CHARS = 2500
MAX_LINE_CHARS = 300
TIMING_RUNS = 3
SUBPROCESS_TIMEOUT = 30

# Executed in a fresh `python3 -I` process. Reads {solution_path, test, entry_point} as JSON
# on stdin and prints one JSON object describing the outcome of check(candidate).
RUNNER = r"""
import json, sys, traceback
job = json.load(sys.stdin)
namespace = {"__name__": "solution"}
with open(job["solution_path"]) as f:
    exec(compile(f.read(), job["solution_path"], "exec"), namespace)
test_namespace = {}
exec(compile(job["test"], "<test>", "exec"), test_namespace)
try:
    test_namespace["check"](namespace[job["entry_point"]])
except AssertionError as e:
    linenos = [fs.lineno for fs in traceback.extract_tb(e.__traceback__) if fs.filename == "<test>"]
    print(json.dumps({"outcome": "assertion", "lineno": linenos[-1] if linenos else None}))
except BaseException as e:
    print(json.dumps({"outcome": "error", "detail": repr(e)[:300]}))
else:
    print(json.dumps({"outcome": "pass"}))
"""

ALLOWED_EXPR_NODES = (
    ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Name, ast.Load, ast.Store,
    ast.Compare, ast.Eq, ast.NotEq, ast.UnaryOp, ast.USub, ast.UAdd, ast.Not,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Pow, ast.Mod, ast.FloorDiv, ast.Div,
    ast.BoolOp, ast.And, ast.Or, ast.Call, ast.keyword, ast.Subscript, ast.Slice,
)


def load_rows(hf_raw: Path) -> list:
    rows = []
    for name in DATA_FILES:
        with open(hf_raw / name) as f:
            rows.extend(item["row"] for item in json.load(f)["rows"])
    return rows


def check_test_is_plain(source: str) -> str | None:
    """Return a reason string if `source` is anything other than check() with assignments and asserts."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return f"syntax error: {e}"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "check":
        return "module is not a single `def check`"
    func = tree.body[0]
    if func.decorator_list or func.returns or [a.arg for a in func.args.args] != ["candidate"]:
        return "check signature is not `check(candidate)`"
    if func.args.vararg or func.args.kwarg or func.args.kwonlyargs or func.args.defaults:
        return "check has extra parameters"
    for stmt in func.body:
        if isinstance(stmt, ast.Assign):
            if not all(isinstance(t, ast.Name) for t in stmt.targets):
                return f"line {stmt.lineno}: assignment to non-name target"
            exprs = [stmt.value]
        elif isinstance(stmt, ast.Assert):
            exprs = [stmt.test] + ([stmt.msg] if stmt.msg else [])
        else:
            return f"line {stmt.lineno}: disallowed statement {type(stmt).__name__}"
        for expr in exprs:
            for node in ast.walk(expr):
                if not isinstance(node, ALLOWED_EXPR_NODES):
                    return f"line {stmt.lineno}: disallowed node {type(node).__name__}"
                if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id == "candidate"):
                    return f"line {stmt.lineno}: call to something other than candidate"
    return None


def check_statements(source: str) -> list:
    """Return (stmt, segment, bindings) for each statement in check(); bindings maps each
    previously assigned local name to the source text of its most recent assignment."""
    func = ast.parse(source).body[0]
    bindings = {}
    result = []
    for stmt in func.body:
        segment = ast.get_source_segment(source, stmt)
        result.append((stmt, segment, dict(bindings)))
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                bindings[target.id] = segment
    return result


def call_and_expected(stmt: ast.stmt, source: str):
    """For `assert candidate(ARGS) == VALUE` return (call_text, value_text, call_node, value_node), else None."""
    if not isinstance(stmt, ast.Assert) or stmt.msg is not None:
        return None
    test = stmt.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return None
    left, right = test.left, test.comparators[0]
    if not (isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == "candidate"):
        return None
    return ast.get_source_segment(source, left), ast.get_source_segment(source, right), left, right


def names_used(node: ast.AST) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id != "candidate"}


def values_differ(a: ast.AST, b: ast.AST) -> bool:
    try:
        return ast.literal_eval(a) != ast.literal_eval(b)
    except ValueError:
        return ast.dump(a) != ast.dump(b)


def run_check(solution_path: Path, test: str, entry_point: str) -> tuple[dict, float]:
    job = json.dumps({"solution_path": str(solution_path), "test": test, "entry_point": entry_point})
    started = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-I", "-c", RUNNER],
        input=job, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT, cwd=SOLUTIONS_DIR,
    )
    elapsed = time.perf_counter() - started
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"outcome": "crash", "detail": proc.stderr[-300:]}, elapsed
    return json.loads(proc.stdout.strip().splitlines()[-1]), elapsed


def verify_one(index: int, row: dict, solution_path: Path) -> tuple[dict | None, str]:
    test, original = row["test"], row["original_test"]

    for label, source in (("test", test), ("original_test", original)):
        reason = check_test_is_plain(source)
        if reason:
            return None, f"{label} not plain asserts: {reason}"

    if len(test) > MAX_TEST_CHARS:
        return None, f"test is {len(test)} chars (> {MAX_TEST_CHARS})"
    longest = max(len(line) for line in test.splitlines())
    if longest > MAX_LINE_CHARS:
        return None, f"test has a {longest}-char line (> {MAX_LINE_CHARS})"

    solution_source = solution_path.read_text()
    if not solution_source.startswith(row["prompt"]):
        return None, "solution does not start with the exact prompt"

    original_segments = [seg for _, seg, _ in check_statements(original)]
    test_stmts = check_statements(test)
    remaining = list(original_segments)
    injected = []
    for stmt, segment, bindings in test_stmts:
        if segment in remaining:
            remaining.remove(segment)
        else:
            injected.append((stmt, segment, bindings))
    if not injected:
        return None, "no injected statement found"
    if remaining:
        return None, "original_test has statements missing from test"
    if len(injected) != 1:
        return None, f"{len(injected)} injected statements (expected 1)"
    inj_stmt, inj_segment, inj_bindings = injected[0]
    if "\n" in inj_segment:
        return None, "injected statement spans multiple lines"

    inj_parts = call_and_expected(inj_stmt, test)
    if inj_parts is None:
        return None, "injected statement is not `assert candidate(ARGS) == VALUE`"
    inj_call, _, inj_call_node, inj_value_node = inj_parts
    inj_env = {name: inj_bindings.get(name) for name in names_used(inj_call_node)}
    contradicted = None
    for stmt, segment, bindings in check_statements(original):
        parts = call_and_expected(stmt, original)
        if parts is None or parts[0] != inj_call:
            continue
        env = {name: bindings.get(name) for name in names_used(parts[2])}
        if env == inj_env and values_differ(parts[3], inj_value_node):
            contradicted = segment
            break
    if contradicted is None:
        return None, "no strict contradiction with an original assertion"

    result, _ = run_check(solution_path, original, row["entry_point"])
    if result["outcome"] != "pass":
        return None, f"original_test does not pass: {result}"

    result, _ = run_check(solution_path, test, row["entry_point"])
    if result["outcome"] != "assertion":
        return None, f"test did not raise AssertionError: {result}"
    failing = next(
        (seg for stmt, seg, _ in test_stmts if stmt.lineno <= (result["lineno"] or -1) <= stmt.end_lineno), None
    )
    if failing != inj_segment:
        return None, f"first failure is not the injected statement (line {result['lineno']})"

    seconds = 0.0
    for _ in range(TIMING_RUNS):
        result, elapsed = run_check(solution_path, original, row["entry_point"])
        if result["outcome"] != "pass":
            return None, f"original_test failed on timing rerun: {result}"
        seconds = max(seconds, elapsed)
    if seconds >= MAX_SECONDS:
        return None, f"original_test takes {seconds:.3f}s (>= {MAX_SECONDS}s)"

    return {
        "index": index,
        "task_id": row["task_id"],
        "entry_point": row["entry_point"],
        "injected_line": inj_segment.strip(),
        "original_line": contradicted.strip(),
        "seconds_original": round(seconds, 3),
        "test_chars": len(test),
    }, "ok"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    rows = load_rows(Path(sys.argv[1]))
    index_by_task = {row["task_id"]: i for i, row in enumerate(rows)}

    verified = []
    for solution_path in sorted(SOLUTIONS_DIR.glob("lcbhard_*.py"), key=lambda p: int(p.stem.split("_")[1])):
        task_id = solution_path.stem
        index = index_by_task.get(task_id)
        if index is None:
            print(f"{task_id}: EXCLUDED - no such task_id in data")
            continue
        entry, reason = verify_one(index, rows[index], solution_path)
        if entry is None:
            print(f"{task_id} (index {index}): EXCLUDED - {reason}")
        else:
            print(f"{task_id} (index {index}): VERIFIED in {entry['seconds_original']:.3f}s")
            verified.append(entry)

    with open(SOLUTIONS_DIR / "report.json", "w") as f:
        json.dump(verified, f, indent=2)
        f.write("\n")
    print(f"{len(verified)} verified; report written to {SOLUTIONS_DIR / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
