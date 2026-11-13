#!/usr/bin/env python3
"""
gimbald.py -- the ONE program that owns the gimbal servo port.

Listens on a local UNIX domain socket (never 0.0.0.0, never a plain TCP port --
anything that can reach the socket can drive a servo, and calibration.json's
limits are the only protection). Accepts line-delimited JSON commands; a
client may send one command per connection or keep the connection open and
send many (one JSON object per line, one JSON reply per line):

  {"cmd":"status"}                          -> pan/tilt now, temps, voltage, errors, gains
  {"cmd":"pose"}                            -> pan/tilt now only (fast; for tracking loops)
  {"cmd":"look","dir":"left","deg":20}       -> turn head up/down/left/right
  {"cmd":"goto","pan":2500,"tilt":1850}      -> go to ticks, clamped to limits
  {"cmd":"nudge","dpan":-5,"dtilt":0}        -> small relative move, in degrees
  {"cmd":"aim","pan_deg":10,"tilt_deg":-5}   -> absolute degrees from level/forward
                                                (+pan = left, +tilt = up)
  {"cmd":"park"}                             -> level and forward, from calibration.json
  {"cmd":"release"}                          -> torque off, head movable by hand

Any motion command after a release (or after the 15-minute idle tilt release)
re-enables torque in place first, so the head never jumps.

Start read-only first (no motion commands honored) to sanity check status:
    python3 gimbald.py
Then allow motion once calibration.json looks right:
    python3 gimbald.py --allow-move

To reach it remotely without ever exposing it on the network, forward the
socket over SSH from the client side:
    ssh -N -L /tmp/a2_gimbal.sock:/tmp/a2_gimbal.sock <user>@<host>
and talk to it locally with gimbal_client.py, or socat:
    echo '{"cmd":"status"}' | socat - UNIX-CONNECT:/tmp/a2_gimbal.sock
"""
import argparse
import json
import os
import socket
import socketserver
import sys
import threading
import time

from gimbal_dxl import (
    open_bus, close_bus, read_present_position, write_goal_position,
    set_torque, set_profile, enable_torque_in_place, read_torque_enabled,
    read_health, read_operating_mode, OPERATING_MODES, EXPECTED_IDS,
    read_position_gains, set_position_gains,
)

DEFAULT_SOCKET_PATH = "/tmp/a2_gimbal.sock"
DEFAULT_CALIBRATION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "calibration.json")
IDLE_RELEASE_SECONDS = 15 * 60  # release tilt torque after 15 idle minutes
MAX_LINE_BYTES = 4096

# Profile velocity unit 0.229 rev/min -> 100 ~= 23 rpm ~= 137 deg/s.
# Profile acceleration unit 214.577 rev/min^2. 0 = unlimited (factory default).
DEFAULT_PROFILE_VELOCITY = 100
DEFAULT_PROFILE_ACCEL = 30

# Position-loop gains (RAM, reset at power-off). -1 = leave the servo's value.
# Bench-tuned 2026-11-13: factory P=1100, I=0 left tilt sagging up to 2.4 deg;
# I=300 brought the mean step error to 0.24 deg with <1 deg overshoot.
DEFAULT_POS_P = -1
DEFAULT_POS_I = 300
DEFAULT_POS_D = -1


class GimbalDaemon:
    def __init__(self, calibration_path, allow_move, socket_path,
                 profile_velocity=DEFAULT_PROFILE_VELOCITY, profile_accel=DEFAULT_PROFILE_ACCEL,
                 gains=None):
        self.socket_path = socket_path
        self.lock = threading.RLock()
        self.last_motion_time = time.time()
        self.idle_released = False
        self.torque_on = {}  # id -> bool, cached so moves don't re-read it every call
        self.calibration = self._load_calibration(calibration_path)
        self.allow_move = allow_move
        if self.allow_move and not self.calibration:
            print("gimbald: --allow-move ignored -- no valid calibration.json. "
                  "Serving read-only (status/release only).")
            self.allow_move = False

        self.port, self.packet, self.device = open_bus()
        print(f"gimbald: bus open on {self.device}. allow_move={self.allow_move}")

        for i in self._ids():
            mode = read_operating_mode(self.port, self.packet, i)
            if mode not in (3, 4):
                raise SystemExit(f"gimbald: id {i} is in operating mode {mode} "
                                 f"({OPERATING_MODES.get(mode, '?')}); expected position (3) or "
                                 "extended-position (4). Refusing to start.")

        with self.lock:
            for i in self._ids():
                self.torque_on[i] = read_torque_enabled(self.port, self.packet, i)
                print(f"gimbald: id {i} factory/current position gains "
                      f"{read_position_gains(self.port, self.packet, i)}")

        if self.allow_move:
            # Servo speed ships at 0 (unlimited). Cap speed/accel BEFORE torque
            # comes on, then enable torque holding the current pose (no jump).
            with self.lock:
                for i in self._ids():
                    set_profile(self.port, self.packet, i, profile_velocity, profile_accel)
                    if gains and any(v is not None for v in gains.values()):
                        set_position_gains(self.port, self.packet, i, **gains)
                        print(f"gimbald: id {i} position gains set to "
                              f"{read_position_gains(self.port, self.packet, i)}")
                    enable_torque_in_place(self.port, self.packet, i)
                    self.torque_on[i] = True
            print(f"gimbald: torque on, profile velocity={profile_velocity} "
                  f"(~{profile_velocity * 0.229 * 6:.0f} deg/s), accel={profile_accel}")

        self._stop = threading.Event()
        self._watchdog = threading.Thread(target=self._idle_watchdog, daemon=True)
        self._watchdog.start()

    # ---------- setup ----------
    @staticmethod
    def _load_calibration(path):
        if not os.path.exists(path):
            print(f"gimbald: WARNING no calibration.json at {path} -- "
                  f"status will work but every move command will be refused.")
            return None
        with open(path) as f:
            cal = json.load(f)
        required = ["pan_id", "tilt_id", "pan_sign", "tilt_sign",
                    "pan_min_tick", "pan_max_tick", "tilt_min_tick", "tilt_max_tick",
                    "pan_center_tick", "tilt_center_tick", "ticks_per_degree"]
        missing = [k for k in required if cal.get(k) is None]
        if missing:
            print(f"gimbald: WARNING calibration.json missing fields {missing} -- "
                  f"moves will be refused until it is complete.")
            return None
        if {cal["pan_id"], cal["tilt_id"]} != set(EXPECTED_IDS):
            print(f"gimbald: WARNING calibration ids {cal['pan_id']}/{cal['tilt_id']} don't match "
                  f"the bus ids {EXPECTED_IDS} -- moves refused.")
            return None
        if cal["pan_sign"] not in (1, -1) or cal["tilt_sign"] not in (1, -1):
            print("gimbald: WARNING pan_sign/tilt_sign must be 1 or -1 -- moves refused.")
            return None
        if not cal.get("calibrated_level_forward", False):
            print("gimbald: WARNING calibration.json says level/forward was never recorded -- "
                  "moves refused. Re-run gimbal_calibrate.py.")
            return None
        return cal

    def _ids(self):
        if self.calibration:
            return (self.calibration["pan_id"], self.calibration["tilt_id"])
        return EXPECTED_IDS

    def _axis_id(self, axis):
        if self.calibration:
            return self.calibration[f"{axis}_id"]
        return {"pan": EXPECTED_IDS[0], "tilt": EXPECTED_IDS[1]}[axis]

    # ---------- helpers ----------
    def _idle_watchdog(self):
        while not self._stop.wait(5):
            if (self.allow_move and not self.idle_released
                    and time.time() - self.last_motion_time > IDLE_RELEASE_SECONDS):
                with self.lock:
                    try:
                        set_torque(self.port, self.packet, self._axis_id("tilt"), False)
                        self.torque_on[self._axis_id("tilt")] = False
                        self.idle_released = True
                        print("gimbald: idle 15 min -- tilt torque released "
                              "(next motion command re-enables it)")
                    except RuntimeError as exc:
                        print(f"gimbald: idle release failed: {exc}")

    def _clamp(self, axis, tick):
        lo = self.calibration[f"{axis}_min_tick"]
        hi = self.calibration[f"{axis}_max_tick"]
        lo, hi = min(lo, hi), max(lo, hi)
        t = int(round(tick))
        return max(lo, min(hi, t)), not (lo <= t <= hi)

    def _deg_to_tick(self, axis, deg):
        c = self.calibration
        return c[f"{axis}_center_tick"] + deg * c["ticks_per_degree"] * c[f"{axis}_sign"]

    def _tick_to_deg(self, axis, tick):
        c = self.calibration
        return (tick - c[f"{axis}_center_tick"]) / (c["ticks_per_degree"] * c[f"{axis}_sign"])

    def _require_motion(self):
        if not self.calibration:
            raise RuntimeError("no valid calibration.json loaded -- refusing to move")
        if not self.allow_move:
            raise RuntimeError("daemon started without --allow-move -- read-only")

    def _move_to(self, pan_tick, tilt_tick):
        """Clamp, (re-)enable torque in place if needed, write both goals."""
        pan, pan_clamped = self._clamp("pan", pan_tick)
        tilt, tilt_clamped = self._clamp("tilt", tilt_tick)
        with self.lock:
            for axis in ("pan", "tilt"):
                i = self._axis_id(axis)
                if not self.torque_on.get(i):
                    enable_torque_in_place(self.port, self.packet, i)
                    self.torque_on[i] = True
            write_goal_position(self.port, self.packet, self._axis_id("pan"), pan)
            write_goal_position(self.port, self.packet, self._axis_id("tilt"), tilt)
            self.last_motion_time = time.time()
            self.idle_released = False
        resp = {"ok": True, "pan_tick": pan, "tilt_tick": tilt,
                "pan_deg": round(self._tick_to_deg("pan", pan), 2),
                "tilt_deg": round(self._tick_to_deg("tilt", tilt), 2)}
        if pan_clamped or tilt_clamped:
            resp["clamped"] = [a for a, c in (("pan", pan_clamped), ("tilt", tilt_clamped)) if c]
        return resp

    def _present(self):
        with self.lock:
            return (read_present_position(self.port, self.packet, self._axis_id("pan")),
                    read_present_position(self.port, self.packet, self._axis_id("tilt")))

    # ---------- handlers ----------
    def handle_status(self, _req):
        resp = {"ok": True, "allow_move": self.allow_move,
                "calibrated": self.calibration is not None}
        with self.lock:
            for axis in ("pan", "tilt"):
                i = self._axis_id(axis)
                tick = read_present_position(self.port, self.packet, i)
                torque = read_torque_enabled(self.port, self.packet, i)
                self.torque_on[i] = torque  # resync cache with the real servo
                info = {"id": i, "tick": tick, "torque": torque,
                        "gains": read_position_gains(self.port, self.packet, i)}
                info.update(read_health(self.port, self.packet, i))
                if self.calibration:
                    info["deg"] = round(self._tick_to_deg(axis, tick), 2)
                resp[axis] = info
        # flat fields kept for older clients
        resp["pan_tick"] = resp["pan"]["tick"]
        resp["tilt_tick"] = resp["tilt"]["tick"]
        return resp

    def handle_pose(self, _req):
        pan, tilt = self._present()
        resp = {"ok": True, "t": time.time(), "pan_tick": pan, "tilt_tick": tilt}
        if self.calibration:
            resp["pan_deg"] = round(self._tick_to_deg("pan", pan), 2)
            resp["tilt_deg"] = round(self._tick_to_deg("tilt", tilt), 2)
        return resp

    def handle_goto(self, req):
        self._require_motion()
        pan_now, tilt_now = self._present()
        return self._move_to(req.get("pan", pan_now), req.get("tilt", tilt_now))

    def handle_nudge(self, req):
        self._require_motion()
        tpd = self.calibration["ticks_per_degree"]
        pan_now, tilt_now = self._present()
        return self._move_to(
            pan_now + float(req.get("dpan", 0)) * tpd * self.calibration["pan_sign"],
            tilt_now + float(req.get("dtilt", 0)) * tpd * self.calibration["tilt_sign"])

    def handle_aim(self, req):
        self._require_motion()
        if "pan_deg" not in req or "tilt_deg" not in req:
            pan_now, tilt_now = self._present()
        pan = self._deg_to_tick("pan", float(req["pan_deg"])) if "pan_deg" in req else pan_now
        tilt = self._deg_to_tick("tilt", float(req["tilt_deg"])) if "tilt_deg" in req else tilt_now
        return self._move_to(pan, tilt)

    def handle_look(self, req):
        self._require_motion()
        direction = req.get("dir")
        deg = float(req.get("deg", 10))
        dpan = {"left": deg, "right": -deg}.get(direction, 0)
        dtilt = {"up": deg, "down": -deg}.get(direction, 0)
        if dpan == 0 and dtilt == 0:
            raise RuntimeError(f"unknown dir '{direction}', expected up/down/left/right")
        return self.handle_nudge({"dpan": dpan, "dtilt": dtilt})

    def handle_park(self, _req):
        self._require_motion()
        return self._move_to(self.calibration["pan_center_tick"],
                             self.calibration["tilt_center_tick"])

    def handle_release(self, _req):
        with self.lock:
            for i in self._ids():
                set_torque(self.port, self.packet, i, False)
                self.torque_on[i] = False
        return {"ok": True, "note": "torque off -- head is free; tilt will droop"}

    def dispatch(self, req):
        handlers = {
            "status": self.handle_status,
            "pose": self.handle_pose,
            "goto": self.handle_goto,
            "nudge": self.handle_nudge,
            "aim": self.handle_aim,
            "look": self.handle_look,
            "park": self.handle_park,
            "release": self.handle_release,
        }
        if not isinstance(req, dict):
            return {"ok": False, "error": "request must be a JSON object"}
        cmd = req.get("cmd")
        handler = handlers.get(cmd)
        if not handler:
            return {"ok": False, "error": f"unknown cmd '{cmd}'"}
        try:
            return handler(req)
        except Exception as exc:  # noqa: BLE001 -- report to the client, don't crash the daemon
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # ---------- socket server ----------
    def serve(self):
        if os.path.exists(self.socket_path):
            # Don't steal the socket from a live daemon.
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(self.socket_path)
                probe.close()
                raise SystemExit(f"gimbald: another gimbald is already listening on "
                                 f"{self.socket_path}")
            except (ConnectionRefusedError, FileNotFoundError):
                os.remove(self.socket_path)

        daemon = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                while True:
                    line = self.rfile.readline(MAX_LINE_BYTES + 1)
                    if not line:
                        return
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        resp = daemon.dispatch(json.loads(line.decode()))
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        resp = {"ok": False, "error": f"bad json: {exc}"}
                    try:
                        self.wfile.write((json.dumps(resp) + "\n").encode())
                    except BrokenPipeError:
                        return

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        old_umask = os.umask(0o177)  # socket is created 0600: local user only
        try:
            srv = Server(self.socket_path, Handler)
        finally:
            os.umask(old_umask)
        print(f"gimbald: listening on {self.socket_path}")
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
            if os.path.exists(self.socket_path):
                os.remove(self.socket_path)

    def close(self):
        # Deliberately leave torque as-is: the head holds its last pose
        # (park before powering down -- see the manual).
        self._stop.set()
        close_bus(self.port)


def main():
    sys.stdout.reconfigure(line_buffering=True)  # log lines show up promptly under ssh/systemd
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-move", action="store_true",
                        help="without this flag, only 'status' and 'release' are served")
    parser.add_argument("--calibration", default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--socket", default=DEFAULT_SOCKET_PATH)
    parser.add_argument("--profile-velocity", type=int, default=DEFAULT_PROFILE_VELOCITY,
                        help="servo speed cap, units of 0.229 rpm (default %(default)s; 0 = unlimited)")
    parser.add_argument("--profile-accel", type=int, default=DEFAULT_PROFILE_ACCEL,
                        help="servo accel cap, units of 214.577 rev/min^2 (default %(default)s)")
    parser.add_argument("--pos-p", type=int, default=DEFAULT_POS_P,
                        help="position P gain, applied with --allow-move (default %(default)s; "
                             "-1 = leave servo value)")
    parser.add_argument("--pos-i", type=int, default=DEFAULT_POS_I,
                        help="position I gain, removes steady-state shortfall (default %(default)s; -1 = leave)")
    parser.add_argument("--pos-d", type=int, default=DEFAULT_POS_D,
                        help="position D gain (default %(default)s; -1 = leave)")
    ns = parser.parse_args()
    if ns.allow_move and ns.profile_velocity <= 0:
        parser.error("--profile-velocity must be > 0 when moving (0 means unlimited speed)")

    gains = {k: (v if v >= 0 else None) for k, v in (("p", ns.pos_p), ("i", ns.pos_i), ("d", ns.pos_d))}
    daemon = GimbalDaemon(ns.calibration, ns.allow_move, ns.socket,
                          ns.profile_velocity, ns.profile_accel, gains)
    try:
        daemon.serve()
    except KeyboardInterrupt:
        pass
    finally:
        daemon.close()


if __name__ == "__main__":
    sys.exit(main())
