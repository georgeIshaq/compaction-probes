"""Polls Lambda for one of the given instance types, launches the first free one, and starts the watchdog.

    LAMBDA_STATE=compact2 python3 compact_v2/gpu_wait.py --minutes 40 --max-hours 4 gpu_1x_h100_pcie gpu_1x_h100_sxm5

Exit 0 after a launch, 2 when the window ends with nothing launched, 1 when a launch was refused with a state file left.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lambda_ctl as L

p = argparse.ArgumentParser()
p.add_argument("types", nargs="+")
p.add_argument("--minutes", type=float, default=40)
p.add_argument("--max-hours", type=float, default=4)
a = p.parse_args()
end = time.time() + a.minutes * 60
while time.time() < end:
    try:
        avail = L.api("instance-types")
        for name in a.types:
            regions = [r["name"] for r in avail.get(name, {}).get("regions_with_capacity_available", [])]
            if regions:
                L.launch(name, regions[0], a.max_hours)
                subprocess.Popen([sys.executable, str(L.ROOT / "lambda_ctl.py"), "watchdog"],
                                 stdout=open(L.ROOT / "state" / f"watchdog-{L.STATE.stem}.log", "a"),
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                print("LAUNCHED", name, regions[0], flush=True)
                sys.exit(0)
    except SystemExit as e:
        if e.code == 0:
            raise
        print(time.strftime("%H:%M:%S"), "launch refused:", e.code, flush=True)
        if L.STATE.exists():
            sys.exit(1)
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "poll error:", type(e).__name__, flush=True)
    time.sleep(20)
print("NO CAPACITY in", a.minutes, "minutes")
sys.exit(2)
