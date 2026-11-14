#!/usr/bin/env python3
"""
enroll_face.py -- teach the tracker a face, so follow_face.py --person NAME
follows only that person.

Captures --samples frames from the D455 (largest face in each), embeds them
with the same YuNet + ArcFace pipeline follow_face.py uses, keeps the --keep
views most central to the set (outlier poses dropped -- same rule as
Astro_dog's vision/enroll.py), and stores them in face_gallery.db.

Look at the camera; turn your head a little left/right/up/down while it runs.
Run it again in different lighting to add more views.

    python3 enroll_face.py sherwin
    python3 enroll_face.py --list
    python3 enroll_face.py --forget sherwin

The gallery is personal biometric data: it stays local and is git-ignored.
Enrolling never moves the gimbal.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from face_gallery import Gallery, cosine  # noqa: E402
from face_id import FaceRecognizer  # noqa: E402

FACE_MODEL = os.path.join(HERE, "face_detection_yunet.onnx")
DEFAULT_GALLERY = os.path.join(HERE, "face_gallery.db")


def list_gallery(path):
    g = Gallery(path)
    try:
        print(f"gallery {path}: {g.count()} view(s)")
        counts = {}
        for name, _ in g.all():
            counts[name] = counts.get(name, 0) + 1
        for name in sorted(counts):
            print(f"  {name}: {counts[name]} view(s)")
    finally:
        g.close()


def enroll(name, samples, keep, gallery_path, show, interval=0.6):
    rec = FaceRecognizer()
    print(f"ArcFace on {rec.device}", flush=True)
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    try:
        pipe.start(cfg)
    except RuntimeError as exc:
        sys.exit(f"could not start the D455 colour stream ({exc}). "
                 "Stop follow_face.py first -- only one program can open the camera.")
    det = cv2.FaceDetectorYN_create(FACE_MODEL, "", (848, 480), score_threshold=0.85)

    collected, tries, t0 = [], 0, time.time()
    print(f"capturing {samples} views of '{name}' (~{samples * (interval + 0.05):.0f} s) -- "
          "slowly turn your head left, right, up and down. Ctrl-C to stop early.", flush=True)
    try:
        for _ in range(5):  # let auto-exposure settle
            pipe.wait_for_frames(1000)
        while len(collected) < samples and tries < samples * 10:
            tries += 1
            frame = np.asanyarray(pipe.wait_for_frames(1000).get_color_frame().get_data()).copy()
            _, faces = det.detect(frame)
            if faces is not None and len(faces) > 1:
                print("  more than one face in view -- skipping frame (only the person "
                      "being enrolled should be visible)", flush=True)
                time.sleep(0.3)
                continue
            if faces is None or len(faces) == 0:
                continue
            f = faces[0]
            collected.append(rec.embed(frame, f))
            print(f"  view {len(collected)}/{samples}  score={f[14]:.2f}  "
                  f"size={int(f[2])}x{int(f[3])}px", flush=True)
            if show:
                x, y, w, h = map(int, f[:4])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.imshow("enroll_face", frame)
                cv2.waitKey(1)
            time.sleep(interval)  # give the head time to turn between views
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        cv2.destroyAllWindows()

    if len(collected) < 3:
        sys.exit(f"only {len(collected)} usable view(s) captured -- nothing saved. "
                 "Face the camera alone, in reasonable light, and try again.")

    emb = np.stack(collected)
    if len(emb) > keep:
        centroid = emb.mean(axis=0)
        order = np.argsort([-cosine(e, centroid) for e in emb])[:keep]
        emb = emb[order]
    spread = min(cosine(a, b) for a in emb for b in emb)
    print(f"kept {len(emb)} of {len(collected)} views ({time.time() - t0:.1f}s); "
          f"lowest self-similarity {spread:.2f} (same person is typically > 0.5)")

    g = Gallery(gallery_path)
    try:
        others = [(n, e) for n, e in g.all() if n != name.strip().lower()]
        if others:
            worst = max(others, key=lambda ne: max(cosine(ne[1], e) for e in emb))
            s = max(cosine(worst[1], e) for e in emb)
            if s >= 0.4:
                print(f"WARNING: these views also match '{worst[0]}' at {s:.2f}. "
                      "Was the right person in front of the camera?")
        for e in emb:
            g.enroll(name, e)
        total = sum(1 for n, _ in g.all() if n == name.strip().lower())
        print(f"'{name.strip().lower()}' now has {total} view(s) in {gallery_path}")
    finally:
        g.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--keep", type=int, default=5)
    ap.add_argument("--gallery", default=DEFAULT_GALLERY)
    ap.add_argument("--list", action="store_true", help="list enrolled names and exit")
    ap.add_argument("--forget", metavar="NAME", help="delete every view of NAME and exit")
    ap.add_argument("--interval", type=float, default=0.6,
                    help="seconds between views, so you can turn your head (default 0.6)")
    ap.add_argument("--show", action="store_true", help="show the camera while capturing")
    ns = ap.parse_args()

    if ns.list:
        list_gallery(ns.gallery)
        return 0
    if ns.forget:
        g = Gallery(ns.gallery)
        try:
            print(f"removed {g.forget(ns.forget)} view(s) of '{ns.forget.lower()}'")
        finally:
            g.close()
        return 0
    if not ns.name:
        ap.error("give a name to enroll, or --list / --forget NAME")
    enroll(ns.name, ns.samples, ns.keep, ns.gallery, ns.show, ns.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
