"""
frame_share.py -- let other programs see the D455 frames follow_face.py owns.

A RealSense can be opened by only one program. follow_face.py owns it (the
camera rides on the gimbal) and, with --share-frames, publishes every raw
frame here so e.g. the Astro_dog vision live view + LLaVA narrator can run at
the same time (its camera_source "shared" kind is the client).

Protocol (local UNIX socket, 0600, newline-framed header + raw payload):
  client -> "<last_seq>\\n"
  server -> waits up to 1 s for a frame newer than last_seq, then
            '{"seq":N,"w":W,"h":H,"depth":bool,"depth_scale":S,"fx":..,"fy":..,
              "ppx":..,"ppy":..,"t":unix_time}\\n'
            + W*H*3 bytes BGR colour (unannotated)
            + W*H*2 bytes uint16 depth aligned to colour (only if "depth")
            or '{"seq":last_seq,"timeout":true}\\n' with no payload.
"""
import json
import os
import socketserver
import threading
import time

DEFAULT_PATH = "/tmp/a2_frames.sock"


class FrameServer:
    def __init__(self, path=DEFAULT_PATH, intrinsics=None, depth_scale=None):
        self.path = path
        self.meta = {"depth_scale": depth_scale, **(intrinsics or {})}
        self.cond = threading.Condition()
        self.seq = 0
        self.color = None
        self.depth = None
        self.t = 0.0
        self.clients = 0

        server = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                with server.cond:
                    server.clients += 1
                try:
                    for line in self.rfile:
                        try:
                            last = int(line.strip() or 0)
                        except ValueError:
                            return
                        with server.cond:
                            server.cond.wait_for(lambda: server.seq > last, timeout=1.0)
                            if server.seq <= last or server.color is None:
                                payload = None
                            else:
                                seq, color, depth, t = server.seq, server.color, server.depth, server.t
                                payload = True
                        if payload is None:
                            self.wfile.write(json.dumps({"seq": last, "timeout": True}).encode() + b"\n")
                            continue
                        h, w = color.shape[:2]
                        head = {"seq": seq, "w": w, "h": h, "depth": depth is not None, "t": t,
                                **server.meta}
                        self.wfile.write(json.dumps(head).encode() + b"\n")
                        self.wfile.write(memoryview(color).cast("B"))
                        if depth is not None:
                            self.wfile.write(memoryview(depth).cast("B"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with server.cond:
                        server.clients -= 1

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        if os.path.exists(path):
            os.remove(path)  # stale socket; follow_face's own single-instance check runs first
        old = os.umask(0o177)
        try:
            self.srv = Server(path, Handler)
        finally:
            os.umask(old)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def publish(self, color, depth=None):
        """Hand over the newest frame. Arrays must not be modified afterwards (pass copies)."""
        with self.cond:
            self.color, self.depth, self.t = color, depth, time.time()
            self.seq += 1
            self.cond.notify_all()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        if os.path.exists(self.path):
            os.remove(self.path)
