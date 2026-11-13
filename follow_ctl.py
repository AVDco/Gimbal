#!/usr/bin/env python3
"""
follow_ctl.py -- pause / continue the running follow_face.py from any terminal.

    python3 follow_ctl.py pause      # stop following; head holds still
    python3 follow_ctl.py resume     # continue following (alias: continue)
    python3 follow_ctl.py status     # paused?, face seen?, pan/tilt
    python3 follow_ctl.py park       # go level/forward and pause (alias: home)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "a2-gimbal-kit"))
from gimbal_client import GimbalClient  # noqa: E402

CONTROL_SOCKET_PATH = "/tmp/a2_follow.sock"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pause", "resume", "continue", "status", "park", "home"])
    ap.add_argument("--socket", default=CONTROL_SOCKET_PATH)
    ns = ap.parse_args()
    try:
        c = GimbalClient(ns.socket)
    except (FileNotFoundError, ConnectionRefusedError):
        sys.exit("follow_face.py is not running (no control socket at " + ns.socket + ")")
    try:
        resp = c.send({"cmd": ns.cmd})
    finally:
        c.close()
    print(json.dumps(resp))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
