"""Pilot DOE and core dataset.  Restartable: finished ids are skipped."""
import sys, time
from gengnd import data
PLAN = {  # family: (pilot, core, seed)
    "srr": (64, 1100, 11), "nested_srr": (96, 1700, 12), "coupled_srr": (64, 1400, 13),
    "meander": (64, 800, 14), "slot_ring": (64, 600, 15), "csrr": (48, 300, 16)}
if __name__ == "__main__":
    t0 = time.time()
    for stage, k, off in (("pilot", 0, 0), ("core", 1, 100)):
        jobs = [j for f, p in PLAN.items() for j in data.doe(f, p[k], p[2] + off, dict(stage=stage))]
        t = time.time()
        r = data.run_batch(jobs, data.RAW / stage, workers=int(sys.argv[1]) if len(sys.argv) > 1 else 6,
                           progress=lambda a, b: print(stage, a, b, round(time.time() - t), flush=True))
        print(stage, len(r), "ok", sum(s == "ok" for _, s in r), round(time.time() - t), "s", flush=True)
    data.process([data.RAW / "pilot", data.RAW / "core"], "v1")
    print("done", round(time.time() - t0), flush=True)
