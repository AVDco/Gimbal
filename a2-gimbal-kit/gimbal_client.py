#!/usr/bin/env python3
"""
gimbal_client.py -- send commands to gimbald (a socat replacement, stdlib only).

    python3 gimbal_client.py status
    python3 gimbal_client.py pose                # fast: positions only
    python3 gimbal_client.py look left 5
    python3 gimbal_client.py nudge -5 0          # dpan dtilt, degrees
    python3 gimbal_client.py aim 10 -5           # pan_deg tilt_deg from level/forward
    python3 gimbal_client.py goto 2500 1850      # ticks
    python3 gimbal_client.py park
    python3 gimbal_client.py release
    python3 gimbal_client.py raw '{"cmd":"status"}'
"""
import argparse
import json
import socket
import sys

DEFAULT_SOCKET_PATH = "/tmp/a2_gimbal.sock"


class GimbalClient:
    """Persistent connection: one JSON line out, one JSON line back."""

    def __init__(self, path=DEFAULT_SOCKET_PATH, timeout=2.0):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(path)
        self.rfile = self.sock.makefile("rb")

    def send(self, req):
        self.sock.sendall((json.dumps(req) + "\n").encode())
        line = self.rfile.readline()
        if not line:
            raise ConnectionError("gimbald closed the connection")
        return json.loads(line)

    def close(self):
        self.rfile.close()
        self.sock.close()


def build_request(ns):
    a = ns.args
    if ns.cmd in ("status", "pose", "park", "release"):
        return {"cmd": ns.cmd}
    if ns.cmd == "look":
        return {"cmd": "look", "dir": a[0], "deg": float(a[1]) if len(a) > 1 else 10}
    if ns.cmd == "nudge":
        return {"cmd": "nudge", "dpan": float(a[0]), "dtilt": float(a[1]) if len(a) > 1 else 0}
    if ns.cmd == "aim":
        return {"cmd": "aim", "pan_deg": float(a[0]), "tilt_deg": float(a[1])}
    if ns.cmd == "goto":
        return {"cmd": "goto", "pan": int(a[0]), "tilt": int(a[1])}
    if ns.cmd == "raw":
        return json.loads(a[0])
    raise SystemExit(f"unknown command {ns.cmd}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "pose", "look", "nudge", "aim", "goto", "park", "release", "raw"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--socket", default=DEFAULT_SOCKET_PATH)
    ns = ap.parse_args()
    try:
        req = build_request(ns)
    except (IndexError, ValueError) as exc:
        ap.error(f"bad arguments for {ns.cmd}: {exc}")
    try:
        c = GimbalClient(ns.socket)
    except (FileNotFoundError, ConnectionRefusedError):
        sys.exit(f"gimbald is not running (no socket at {ns.socket})")
    try:
        resp = c.send(req)
    finally:
        c.close()
    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
