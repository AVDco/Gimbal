#!/usr/bin/env python3
"""Auto-enroll an unknown face using the rig's existing voice name-learning flow.

follow_face.py owns the D455 and publishes raw frames on /tmp/a2_frames.sock.
This program listens there, finds a single face, and compares its ArcFace
embedding to face_gallery.db. When no gallery name matches and the same
unknown face has been seen in several views, it injects ``hello`` into
voice_commander over UDP (:5599). Leeloo/whatever persona is active then asks
"Hello! What is your name?" through the normal Kokoro/Pebble voice path.

The spoken answer is handled by voice_commander's own name capture:

    [name] confirm: Ray       <- "Ray" / "my name is Ray"
    [name] adopted: Ray       <- after "yes" (auto-injected by default)

The face views collected *before* the question are then written to the camera
face gallery and to Astro_dog's vision gallery. The vision live view snapshots
its gallery at startup, so restart it (``./rig.sh restart vision``) to make the
new label visible there; pass --restart-vision to do that automatically.

This program never opens the RealSense itself and never moves the gimbal.
It also ducks LLaVA narration for every voice_commander reply: narration is
paused on the `[tts]` start line and resumed only after local playback ends,
so the two voices never talk over each other.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from face_gallery import DEFAULT_THRESHOLD, Gallery, cosine  # noqa: E402
from face_id import FaceRecognizer  # noqa: E402
from frame_share import DEFAULT_PATH as DEFAULT_FRAME_SOCKET  # noqa: E402

FACE_MODEL = os.path.join(HERE, "face_detection_yunet.onnx")
DEFAULT_GALLERY = os.path.join(HERE, "face_gallery.db")
DEFAULT_VISION_GALLERY = os.path.expanduser("~/aidyn/Astro_dog/vision/face_gallery.db")
DEFAULT_VOICE_LOG = os.path.join(HERE, "logs", "rig", "voice_commander.log")
LLAVA_CTL = os.path.join(HERE, "llava_ctl.sh")

ADOPT_RE = re.compile(r"\[name\]\s+adopted:\s*(.+)", re.I)
CONFIRM_RE = re.compile(r"\[name\]\s+confirm:\s*(.+)", re.I)
QUESTION_RE = re.compile(r"\[tts\]\s*Hello!?\s+What is your name\?", re.I)
# voice_commander logs "[tts] <spoken text>" then metadata, then a done line.
TTS_DONE_RE = re.compile(r"\[tts\].*local playback (?:done|failed)", re.I)
TTS_META_RE = re.compile(
    r"\[tts\]\s*(?:Kokoro|Piper|\(PCM|local playback|stripped|local audio|barge-in|radio)",
    re.I)
TTS_START_RE = re.compile(r"\[tts\]\s+(.+)", re.I)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def canonical_name(raw: str) -> str:
    """Turn a voice log name into a safe lower-case gallery key."""
    s = str(raw or "").strip().strip(".,!?:;\"'")
    s = re.sub(r"^(my name is|this is|call me|i am|i'm|im)\s+", "", s, flags=re.I)
    s = re.sub(r"[^A-Za-z0-9 _-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


def parse_voice_line(line: str) -> tuple[str | None, str | None]:
    """Return ('confirm'|'adopted'|'question', name-or-None) for voice log lines."""
    m = ADOPT_RE.search(line)
    if m:
        return "adopted", canonical_name(m.group(1))
    m = CONFIRM_RE.search(line)
    if m:
        return "confirm", canonical_name(m.group(1))
    if QUESTION_RE.search(line):
        return "question", None
    return None, None


class LogTail:
    """Follow a log file from the current end, surviving truncation/rotation."""

    def __init__(self, path: str):
        self.path = path
        self.pos = 0
        self.inode = None

    def seek_end(self) -> None:
        try:
            st = os.stat(self.path)
            self.pos = st.st_size
            self.inode = st.st_ino
        except OSError:
            self.pos = 0
            self.inode = None

    def lines(self) -> list[str]:
        try:
            st = os.stat(self.path)
        except OSError:
            return []
        if self.inode != st.st_ino or self.pos > st.st_size:
            self.pos = 0
            self.inode = st.st_ino
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.pos)
                data = fh.read()
                self.pos = fh.tell()
        except OSError:
            return []
        return data.decode("utf-8", "replace").splitlines()


class SharedFrames:
    """Minimal client for frame_share.py's /tmp/a2_frames.sock protocol."""

    def __init__(self, path: str, timeout: float):
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(path)
        self.rfile = self.sock.makefile("rb")
        self.last = 0
        self.size = None

    def read(self) -> tuple[dict, np.ndarray] | None:
        self.sock.sendall(f"{self.last}\n".encode())
        line = self.rfile.readline()
        if not line:
            raise OSError("frame server closed the connection")
        head = json.loads(line)
        if head.get("timeout"):
            return None
        w, h = int(head["w"]), int(head["h"])
        n_color = w * h * 3
        n_depth = w * h * 2 if head.get("depth") else 0
        buf = self.rfile.read(n_color + n_depth)
        if len(buf) != n_color + n_depth:
            raise OSError(f"short frame: got {len(buf)}, wanted {n_color + n_depth}")
        color = np.frombuffer(buf[:n_color], np.uint8).reshape(h, w, 3).copy()
        self.last = int(head["seq"])
        self.size = (w, h)
        return head, color

    def close(self) -> None:
        try:
            self.rfile.close()
        except Exception:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


@dataclass
class UnknownTrack:
    ref: np.ndarray
    views: list[np.ndarray] = field(default_factory=list)
    frames: int = 0
    last_sample: float = 0.0


def connect_frames(path: str, timeout: float) -> SharedFrames:
    """Wait for follow_face.py's frame server instead of failing at startup."""
    last_error = ""
    while True:
        try:
            client = SharedFrames(path, timeout)
            log(f"connected to shared frames at {path}")
            return client
        except OSError as exc:
            msg = str(exc)
            if msg != last_error:
                log(f"waiting for frame server at {path}: {msg}")
                last_error = msg
            time.sleep(2.0)


def send_udp(text: str, host: str, port: int) -> None:
    """Inject a transcript into voice_commander exactly like asr/bridge.py does."""
    payload = {"text": text, "language": "en", "is_final": True,
               "confidence": 0.9, "age_ms": 0}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.sendto(json.dumps(payload).encode("utf-8"), (host, port))
    finally:
        sock.close()


def llava_status() -> bool | None:
    """True if narration is on, False if paused, None if it cannot be queried."""
    try:
        result = subprocess.run([LLAVA_CTL, "status"], cwd=HERE, capture_output=True,
                                text=True, timeout=8)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"could not read LLaVA narration state: {exc}")
        return None
    if result.returncode != 0:
        log(f"could not read LLaVA narration state: {(result.stdout or result.stderr).strip()}")
        return None
    if "descriptions: ON" in result.stdout:
        return True
    if "descriptions: PAUSED" in result.stdout:
        return False
    return None


def set_llava(enabled: bool) -> bool:
    """Pause or resume LLaVA descriptions via the existing live-view switch."""
    action = "unpause" if enabled else "pause"
    label = "ON" if enabled else "PAUSED"
    try:
        result = subprocess.run([LLAVA_CTL, action], cwd=HERE, capture_output=True,
                                text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"could not set LLaVA descriptions {label}: {exc}")
        return False
    if result.returncode != 0:
        log(f"could not set LLaVA descriptions {label}: {(result.stdout or result.stderr).strip()}")
        return False
    log(f"LLaVA descriptions {label}")
    return True


class NarrationDucker:
    """Pause LLaVA descriptions for the whole of every voice_commander reply.

    voice_commander logs a [tts] line when it starts a reply and another when
    local playback finishes. Pausing on start and resuming only on done keeps
    LLaVA from talking over the name prompt -- or over any other spoken reply.
    """

    def __init__(self, voice_log: str, poll: float = 0.1, timeout: float = 30.0):
        self.tail = LogTail(voice_log)
        self.poll = poll
        self.timeout = timeout
        self.stop_flag = threading.Event()
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.speaking_until = 0.0
        self.paused_by_us = False

    def start(self) -> None:
        self.tail.seek_end()
        # rig.sh starts this watcher before the live view, so the narration
        # switch may not be answering yet. Keep polling: _begin_speech()
        # re-checks llava_status() on every reply, so ducking arms as soon as
        # the live view comes up instead of being lost for the whole session.
        if llava_status() is None:
            log("LLaVA narration state unavailable yet; ducking will retry on each voice reply")
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name="narration-ducker")
        self.thread.start()
        log("narration ducking armed: LLaVA will pause while the voice speaks")

    def stop(self) -> None:
        self.stop_flag.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        with self.lock:
            if self.paused_by_us:
                set_llava(True)
                self.paused_by_us = False

    def _run(self) -> None:
        while not self.stop_flag.is_set():
            for line in self.tail.lines():
                self.handle(line)
            if self.speaking_until and time.time() >= self.speaking_until:
                self._end_speech("timeout")
            self.stop_flag.wait(self.poll)

    def handle(self, line: str) -> None:
        if TTS_DONE_RE.search(line):
            self._end_speech("done")
            return
        m = TTS_START_RE.search(line)
        if m and not TTS_META_RE.search(line):
            self._begin_speech(m.group(1).strip())

    def _begin_speech(self, text: str) -> None:
        with self.lock:
            self.speaking_until = time.time() + self.timeout
            # If narration was already paused by the user, leave it that way.
            if not self.paused_by_us and llava_status() is True:
                if set_llava(False):
                    self.paused_by_us = True
                    log(f"LLaVA paused while voice says: {text!r}")

    def _end_speech(self, reason: str) -> None:
        with self.lock:
            self.speaking_until = 0.0
            if self.paused_by_us:
                if set_llava(True):
                    log(f"LLaVA descriptions resumed (voice {reason})")
                self.paused_by_us = False


def select_views(views: list[np.ndarray], keep: int) -> list[np.ndarray]:
    """Keep the views closest to the centroid, as enroll_face.py does."""
    arr = np.stack(views)
    if keep <= 0 or len(arr) <= keep:
        return [v.copy() for v in arr]
    centroid = arr.mean(axis=0)
    order = np.argsort([-cosine(v, centroid) for v in arr])[:keep]
    return [arr[i].copy() for i in order]


def ask_for_name(args: argparse.Namespace, tail: LogTail) -> str | None:
    """Trigger the voice question and return the name voice_commander adopted.

    Narration ducking is owned by NarrationDucker, which watches every voice
    reply from start to finish. This function only drives the name exchange.
    """
    if args.dry_run:
        log("DRY RUN: would inject 'hello', auto-confirm, and ask for a name")
        return None

    tail.seek_end()  # ignore any old name conversation in the log
    try:
        send_udp("hello", args.udp_host, args.udp_port)
    except OSError as exc:
        log(f"could not reach voice_commander at {args.udp_host}:{args.udp_port}: {exc}")
        return None
    log(f"asked for a name via UDP {args.udp_host}:{args.udp_port}")

    deadline = time.time() + args.voice_timeout
    auto_confirmed = False
    while time.time() < deadline:
        for line in tail.lines():
            event, value = parse_voice_line(line)
            if event == "question":
                log("voice asked: 'Hello! What is your name?'")
            elif event == "confirm":
                log(f"voice heard candidate name: {value!r}")
                if not args.require_confirmation and not auto_confirmed:
                    auto_confirmed = True
                    try:
                        send_udp("yes", args.udp_host, args.udp_port)
                        log("auto-confirmed the spoken name")
                    except OSError as exc:
                        log(f"auto-confirm failed: {exc}")
                elif args.require_confirmation:
                    log("waiting for the person to say 'yes'")
            elif event == "adopted" and value:
                log(f"voice adopted name: {value!r}")
                return value
        time.sleep(0.15)

    log(f"no name adopted within {args.voice_timeout:.0f}s")
    return None


def enroll_views(name: str, views: list[np.ndarray], args: argparse.Namespace) -> None:
    """Write the collected embeddings to every configured gallery."""
    paths = [args.gallery]
    if args.vision_gallery:
        paths.append(args.vision_gallery)
    unique = list(dict.fromkeys(os.path.abspath(p) for p in paths))

    display = name.title()
    spread = min(cosine(a, b) for a in views for b in views) if len(views) > 1 else 1.0
    log(f"saving {len(views)} view(s) of {name!r} (lowest self-similarity {spread:.2f})")
    for path in unique:
        if args.dry_run:
            log(f"DRY RUN: would enroll in {path}")
            continue
        gallery = Gallery(path)
        try:
            for view in views:
                gallery.enroll(name, view, display=display)
            log(f"enrolled in {path} ({gallery.count()} total view(s))")
        finally:
            gallery.close()


def restart_vision() -> None:
    rig = os.path.join(HERE, "rig.sh")
    log("restarting vision live view to refresh its face gallery")
    try:
        subprocess.run([rig, "restart", "vision"], cwd=HERE, check=False, timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"vision restart failed: {exc}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", default=DEFAULT_FRAME_SOCKET,
                    help=f"shared frame socket (default {DEFAULT_FRAME_SOCKET})")
    ap.add_argument("--frame-timeout", type=float, default=10.0,
                    help="seconds to wait for one shared frame (default 10)")
    ap.add_argument("--gallery", default=DEFAULT_GALLERY,
                    help=f"camera face gallery (default {DEFAULT_GALLERY})")
    ap.add_argument("--vision-gallery", default=DEFAULT_VISION_GALLERY,
                    help=f"Astro_dog vision gallery (default {DEFAULT_VISION_GALLERY})")
    ap.add_argument("--no-vision-gallery", action="store_true",
                    help="only write the camera gallery")
    ap.add_argument("--voice-log", default=DEFAULT_VOICE_LOG,
                    help=f"voice_commander log to watch (default {DEFAULT_VOICE_LOG})")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=5599)
    ap.add_argument("--score", type=float, default=0.85, help="YuNet detection threshold")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help="ArcFace gallery match threshold (default 0.4)")
    ap.add_argument("--known-guard", type=float, default=0.3,
                    help="treat scores this close to a known face as known, to avoid "
                         "asking a temporarily mis-lit enrolled person (default 0.3)")
    ap.add_argument("--track-threshold", type=float, default=0.65,
                    help="cosine needed to call two detections the same unknown face")
    ap.add_argument("--samples", type=int, default=5,
                    help="face views to collect before asking (default 5)")
    ap.add_argument("--sample-interval", type=float, default=0.4,
                    help="seconds between stored views (default 0.4)")
    ap.add_argument("--min-frames", type=int, default=12,
                    help="minimum consecutive unknown detections before asking")
    ap.add_argument("--keep", type=int, default=5, help="views to save per person")
    ap.add_argument("--cooldown", type=float, default=300.0,
                    help="seconds before asking the same unknown face again")
    ap.add_argument("--ask-cooldown", type=float, default=180.0,
                    help="minimum seconds between any two name prompts (default 180)")
    ap.add_argument("--voice-timeout", type=float, default=90.0,
                    help="seconds to wait for voice_commander to adopt a name")
    ap.add_argument("--require-confirmation", action="store_true",
                    help="make the person say 'yes' instead of auto-confirming")
    ap.add_argument("--restart-vision", action="store_true",
                    help="restart the live view after enrolling so it sees the new name")
    ap.add_argument("--once", action="store_true",
                    help="exit after one successful enrollment")
    ap.add_argument("--dry-run", action="store_true",
                    help="detect and log, but do not inject speech or write databases")
    return ap


def main() -> int:
    args = build_parser().parse_args()

    def exit_on_signal(_signum, _frame):
        # Let the finally block stop the ducker and restore narration if needed.
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, exit_on_signal)
    if args.no_vision_gallery:
        args.vision_gallery = None
    args.gallery = os.path.abspath(args.gallery)
    if args.vision_gallery:
        args.vision_gallery = os.path.abspath(args.vision_gallery)
    if not os.path.isabs(args.voice_log):
        args.voice_log = os.path.join(HERE, args.voice_log)
    ducker = NarrationDucker(args.voice_log)

    log("unknown-person enrollment starting")
    gallery = Gallery(args.gallery)
    recognizer = FaceRecognizer()
    log(f"ArcFace on {recognizer.device}; gallery has {gallery.count()} view(s)")
    log(f"gallery names: {', '.join(gallery.names()) or '(none)'}")

    detector = None
    detector_size = None
    cam = connect_frames(args.socket, args.frame_timeout)
    tail = LogTail(args.voice_log)
    if not args.dry_run:
        ducker.start()
    cooldowns: list[tuple[np.ndarray, float]] = []
    last_ask = 0.0  # global rate limit, so two different faces can't talk over each other
    track: UnknownTrack | None = None
    t_log = time.time()

    try:
        while True:
            try:
                item = cam.read()
            except (OSError, ValueError, json.JSONDecodeError, socket.timeout) as exc:
                log(f"frame connection lost ({exc}); reconnecting")
                cam.close()
                cam = connect_frames(args.socket, args.frame_timeout)
                continue
            if item is None:
                continue
            head, frame = item
            w, h = head["w"], head["h"]
            if detector is None or detector_size != (w, h):
                detector = cv2.FaceDetectorYN_create(
                    FACE_MODEL, "", (w, h), score_threshold=args.score)
                detector_size = (w, h)
                log(f"YuNet ready for {w}x{h} shared frames")

            _, faces = detector.detect(frame)
            now = time.time()

            if faces is None or len(faces) != 1:
                count = 0 if faces is None else len(faces)
                if track is not None and count > 1:
                    log(f"{count} faces in view; dropping this unknown track")
                track = None
                continue

            row = faces[0]
            embedding = recognizer.embed(frame, row)
            name, score = gallery.identify(embedding, args.threshold)

            if name:
                if track is not None:
                    log(f"known face {name!r} appeared; dropping unknown track")
                    track = None
                if now - t_log > 15.0:
                    log(f"known face {name!r} ({score:.2f})")
                    t_log = now
                continue

            # A close-but-not-confident match is still someone we already know.
            # follow_face.py uses the same 0.3 "keep" margin for its target lock.
            if score >= args.known_guard:
                if track is not None:
                    log(f"close to known face ({score:.2f}); dropping unknown track")
                    track = None
                continue

            # Unknown face. Do not re-ask someone we just asked but failed to name.
            cooldowns = [(ref, until) for ref, until in cooldowns if until > now]
            if any(cosine(embedding, ref) >= args.track_threshold for ref, _ in cooldowns):
                continue

            if track is None or cosine(embedding, track.ref) < args.track_threshold:
                track = UnknownTrack(ref=embedding, views=[embedding],
                                     frames=1, last_sample=now)
            else:
                track.frames += 1
                if (len(track.views) < args.samples
                        and now - track.last_sample >= args.sample_interval):
                    track.views.append(embedding)
                    track.last_sample = now

            if track.frames < args.min_frames or len(track.views) < args.samples:
                continue

            if now - last_ask < args.ask_cooldown:
                if track.frames == args.min_frames:
                    left = args.ask_cooldown - (now - last_ask)
                    log(f"name-prompt cooldown active ({left:.0f}s left); not asking again yet")
                track = None
                continue

            log(f"unknown face stable: {track.frames} frames, {len(track.views)} views, "
                f"closest known score {score:.2f}")
            last_ask = now
            cooldowns.append((track.ref.copy(), now + args.cooldown))
            admitted = ask_for_name(args, tail)
            if admitted:
                views = select_views(track.views, args.keep)
                enroll_views(admitted, views, args)
                if args.restart_vision:
                    restart_vision()
                track = None
                if args.once:
                    return 0
            else:
                log("name not captured; dropping this unknown track")
                track = None
    except KeyboardInterrupt:
        log("stopped")
        return 0
    finally:
        ducker.stop()
        cam.close()
        gallery.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
