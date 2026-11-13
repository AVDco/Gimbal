#!/usr/bin/env python3
"""
gimbal_calibrate.py -- read-only, guided travel-limit calibration for the A2
camera gimbal.

This script CANNOT move the servos. It never enables torque and never writes a
register; it only reads present position while YOU move the head by hand,
following timed prompts (no keypresses needed):

  1. CENTER   hold the head level and facing forward
  2. LEFT     pan fully left, gently, to the stop, and hold
  3. RIGHT    pan fully right and hold
  4. UP       back to center pan, tilt fully up and hold
  5. DOWN     tilt fully down and hold
  6. CENTER   level and forward again (repeatability check)

From that it derives, without guessing:
  * pan_id / tilt_id   -- the id that moved most during the LEFT/RIGHT phases
  * pan_sign           -- +1 if panning LEFT increases ticks (gimbald: +dpan = left)
  * tilt_sign          -- +1 if tilting UP increases ticks (gimbald: +dtilt = up)
  * min/max ticks      -- the extremes seen, pulled in by --margin-deg so
                          gimbald never drives the head into a hard stop
  * center ticks       -- the level/forward reading

Before you start, torque must be OFF (power-cycle the gimbal, or send
{"cmd":"release"} to gimbald and stop gimbald -- only one program may own
the port).

    python3 gimbal_calibrate.py               # writes calibration.json
    python3 gimbal_calibrate.py --hold 10     # more time per step
    python3 gimbal_calibrate.py --dry-run     # print only, write nothing
"""
import argparse
import json
import os
import sys
import time

from gimbal_dxl import (open_bus, close_bus, read_present_position,
                        read_torque_enabled, EXPECTED_IDS)

TICKS_PER_DEG = 4096 / 360.0
POLL_HZ = 20
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

PHASES = [
    ("center",  "Hold the head LEVEL and facing FORWARD"),
    ("left",    "PAN fully LEFT (gently, to the stop) and HOLD"),
    ("right",   "PAN fully RIGHT (gently, to the stop) and HOLD"),
    ("up",      "Pan back to center, then TILT fully UP and HOLD"),
    ("down",    "TILT fully DOWN (gently, to the stop) and HOLD"),
    ("center2", "Back to LEVEL and FORWARD, and HOLD"),
]


def read_all(port, packet):
    return {i: read_present_position(port, packet, i) for i in EXPECTED_IDS}


def run_phase(port, packet, name, prompt, hold_s, seen):
    """Show live values for hold_s seconds; return the average of the final 0.5 s."""
    print(f"\n>>> {prompt}")
    t_end = time.time() + hold_s
    tail = []
    while True:
        now = time.time()
        pos = read_all(port, packet)
        for i, p in pos.items():
            seen[i]["min"] = min(seen[i]["min"], p)
            seen[i]["max"] = max(seen[i]["max"], p)
        remaining = t_end - now
        if remaining <= 0.5:
            tail.append(pos)
        live = "  ".join(f"id{i}={p:6d}" for i, p in pos.items())
        print(f"    [{name:7s}] {live}   capture in {max(0.0, remaining):4.1f}s ", end="\r", flush=True)
        if remaining <= 0:
            break
        time.sleep(1.0 / POLL_HZ)
    avg = {i: round(sum(s[i] for s in tail) / len(tail)) for i in EXPECTED_IDS}
    print(f"\n    captured {name}: {avg}")
    return avg


def derive(cap, seen, margin_deg):
    c = cap["center"]
    pan_move = {i: abs(cap["left"][i] - cap["right"][i]) for i in EXPECTED_IDS}
    tilt_move = {i: abs(cap["up"][i] - cap["down"][i]) for i in EXPECTED_IDS}
    pan_id = max(pan_move, key=pan_move.get)
    tilt_id = max(tilt_move, key=tilt_move.get)
    problems = []
    if pan_id == tilt_id:
        problems.append(f"the same id ({pan_id}) moved most for both pan and tilt -- "
                        "re-run and move one axis at a time")
        tilt_id = [i for i in EXPECTED_IDS if i != pan_id][0]
    min_span = 10 * TICKS_PER_DEG
    if pan_move[pan_id] < min_span:
        problems.append(f"pan only moved {pan_move[pan_id] / TICKS_PER_DEG:.1f} deg -- did you pan?")
    if tilt_move[tilt_id] < min_span:
        problems.append(f"tilt only moved {tilt_move[tilt_id] / TICKS_PER_DEG:.1f} deg -- did you tilt?")

    pan_sign = 1 if cap["left"][pan_id] > cap["right"][pan_id] else -1
    tilt_sign = 1 if cap["up"][tilt_id] > cap["down"][tilt_id] else -1

    margin = round(margin_deg * TICKS_PER_DEG)

    def limits(i):
        lo, hi = seen[i]["min"] + margin, seen[i]["max"] - margin
        if lo >= hi:
            problems.append(f"id {i}: travel too small for a {margin_deg} deg margin")
        return lo, hi

    pan_lo, pan_hi = limits(pan_id)
    tilt_lo, tilt_hi = limits(tilt_id)

    for axis, i, lo, hi in (("pan", pan_id, pan_lo, pan_hi), ("tilt", tilt_id, tilt_lo, tilt_hi)):
        if not lo <= c[i] <= hi:
            problems.append(f"{axis} center {c[i]} is outside its safe range [{lo}, {hi}]")
        drift = abs(cap["center2"][i] - c[i]) / TICKS_PER_DEG
        if drift > 5:
            problems.append(f"{axis} center differed by {drift:.1f} deg between the first and "
                            "last CENTER step -- re-run and hold steadier")

    cal = {
        "_comment": "Generated by gimbal_calibrate.py (guided, read-only run). "
                    "Limits are the observed end stops pulled in by margin_deg.",
        "pan_id": pan_id,
        "tilt_id": tilt_id,
        "pan_sign": pan_sign,
        "tilt_sign": tilt_sign,
        "pan_min_tick": pan_lo,
        "pan_max_tick": pan_hi,
        "tilt_min_tick": tilt_lo,
        "tilt_max_tick": tilt_hi,
        "pan_center_tick": c[pan_id],
        "tilt_center_tick": c[tilt_id],
        "ticks_per_degree": round(TICKS_PER_DEG, 4),
        "margin_deg": margin_deg,
        "calibrated_level_forward": True,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return cal, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=float, default=7.0, help="seconds per step (default 7)")
    ap.add_argument("--margin-deg", type=float, default=3.0,
                    help="keep this far inside each observed end stop (default 3)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="overwrite an existing calibration file")
    ap.add_argument("--dry-run", action="store_true", help="print the result, write nothing")
    ns = ap.parse_args()

    if os.path.exists(ns.out) and not (ns.force or ns.dry_run):
        sys.exit(f"{ns.out} already exists -- pass --force to replace it (or --dry-run).")

    port, packet, device = open_bus()
    try:
        torqued = [i for i in EXPECTED_IDS if read_torque_enabled(port, packet, i)]
        if torqued:
            sys.exit(f"Torque is ON for id(s) {torqued}, so the head can't be moved by hand. "
                     "Power-cycle the gimbal (or send release to gimbald, then stop gimbald) "
                     "and re-run.")
        print(f"Bus open on {device} (read-only -- no torque, no writes).")
        print(f"Each step lasts {ns.hold:.0f} s; the reading is taken at the END of the step, so "
              "get into position early and hold still. Move gently -- never force a stop.")
        for s in (3, 2, 1):
            print(f"  starting in {s}...", end="\r", flush=True)
            time.sleep(1)

        start = read_all(port, packet)
        seen = {i: {"min": start[i], "max": start[i]} for i in EXPECTED_IDS}
        cap = {}
        for name, prompt in PHASES:
            cap[name] = run_phase(port, packet, name, prompt, ns.hold, seen)
    except KeyboardInterrupt:
        sys.exit("\nAborted -- nothing written.")
    finally:
        close_bus(port)

    cal, problems = derive(cap, seen, ns.margin_deg)
    print("\n--- Calibration result ---")
    for i in EXPECTED_IDS:
        print(f"  id {i}: observed range {seen[i]['min']} .. {seen[i]['max']} "
              f"({(seen[i]['max'] - seen[i]['min']) / TICKS_PER_DEG:.0f} deg)")
    print(json.dumps(cal, indent=2))

    if problems:
        print("\nNOT saved, because:")
        for p in problems:
            print(f"  - {p}")
        return 1
    if ns.dry_run:
        print("\n--dry-run: nothing written.")
        return 0
    with open(ns.out, "w") as f:
        json.dump(cal, f, indent=2)
        f.write("\n")
    print(f"\nSaved {ns.out}. First motion test: start gimbald with --allow-move, keep a hand "
          "near the head, and send a small look left (5 deg) to confirm the signs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
