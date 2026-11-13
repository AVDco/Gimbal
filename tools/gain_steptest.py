#!/usr/bin/env python3
"""
gain_steptest.py -- measure gimbal step response through a running gimbald.

Moves the head through a fixed sequence of aims (all well inside the
calibrated limits), samples the pose for 2 s after each, and reports final
error, overshoot and late jitter. Used to pick gimbald's position gains:

    factory P=1100 I=0  -> mean error 0.75 deg, tilt sag up to 2.4 deg
    P=1100 I=300        -> mean error 0.24 deg, worst 0.37 deg, overshoot < 1 deg

Keep a hand near the head. Needs gimbald --allow-move; stop follow_face first
(or pause it) so the two don't both command the head.

    python3 tools/gain_steptest.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "a2-gimbal-kit"))
from gimbal_client import GimbalClient  # noqa: E402

SEQUENCE = [(15, 0), (15, 10), (0, 0), (-15, -10), (0, 0)]  # (pan_deg, tilt_deg)


def main():
    c = GimbalClient()
    totals = []
    for tp, tt in SEQUENCE:
        p0 = c.send({"cmd": "pose"})
        r = c.send({"cmd": "aim", "pan_deg": tp, "tilt_deg": tt})
        if not r.get("ok"):
            sys.exit(f"aim failed: {r}")
        t0 = time.time()
        samples = []
        while time.time() - t0 < 2.0:
            p = c.send({"cmd": "pose"})
            samples.append((time.time() - t0, p["pan_deg"], p["tilt_deg"]))
            time.sleep(0.03)

        def overshoot(i, target, start):
            d = 1 if target >= start else -1
            return max(0.0, max(d * (s[i] - target) for s in samples))

        fp, ft = samples[-1][1], samples[-1][2]
        late = [s for s in samples if s[0] > 1.5]
        jitter = max(max(s[1] for s in late) - min(s[1] for s in late),
                     max(s[2] for s in late) - min(s[2] for s in late))
        print(f"aim({tp:4},{tt:4}) -> pan {fp:6.2f} (err {fp - tp:+5.2f}, os {overshoot(1, tp, p0['pan_deg']):4.2f})  "
              f"tilt {ft:6.2f} (err {ft - tt:+5.2f}, os {overshoot(2, tt, p0['tilt_deg']):4.2f})  jitter {jitter:4.2f}")
        totals.append(abs(fp - tp) + abs(ft - tt))
    print(f"mean |err| per axis per move = {sum(totals) / len(totals) / 2:.2f} deg")
    st = c.send({"cmd": "status"})
    print("temps", st["pan"]["temp_c"], st["tilt"]["temp_c"],
          "errors", st["pan"]["hw_errors"] + st["tilt"]["hw_errors"], "gains", st["pan"]["gains"])
    c.close()


if __name__ == "__main__":
    main()
