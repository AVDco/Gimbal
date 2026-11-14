#!/usr/bin/env python3
# Copied from ~/aidyn/Astro_dog/vision/face_gallery_test.py; the identity_live IoU test was removed
# (identity_live is not part of this project).
"""Unit tests for the vision gallery matching math — no camera, no model, no DB.

Run: vision/.venv/bin/python vision/face_gallery_test.py

These pin the ONLY decisions that matter for identity and that are easy to break
silently: cosine correctness, the threshold boundary, and the fact that a
too-far query returns None (never a confident wrong name). A face-identity
system that answers a wrong name is worse than one that answers "unknown", so
the below-threshold behaviour is the most important test here.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from face_gallery import cosine, best_match, Gallery  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def unit(seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


def main():
    print("cosine:")
    a = unit(1)
    check("identical vectors -> 1.0", abs(cosine(a, a) - 1.0) < 1e-5)
    check("opposite vectors -> -1.0", abs(cosine(a, -a) + 1.0) < 1e-5)
    check("unnormalised input handled",
          abs(cosine(a * 7.0, a * 3.0) - 1.0) < 1e-5)
    check("orthogonal-ish independent -> |c|<0.15",
          abs(cosine(unit(2), unit(3))) < 0.15)

    print("best_match:")
    # A small gallery: 'sherwin' and 'dimitri', with a query close to sherwin.
    sherwin = unit(10)
    # a *nearby* vector: sherwin + small noise, renormalised -> high cosine
    near = sherwin + 0.15 * unit(11)
    near = near / np.linalg.norm(near)
    dimitri = unit(20)
    gallery = [("sherwin", sherwin), ("dimitri", dimitri)]

    name, score = best_match(near, gallery, threshold=0.4)
    check("near-sherwin matches sherwin", name == "sherwin", f"got {name} {score:.3f}")
    check("near-sherwin score is high", score > 0.4, f"{score:.3f}")

    name, score = best_match(dimitri, gallery, threshold=0.4)
    check("exact dimitri matches dimitri", name == "dimitri", f"got {name} {score:.3f}")

    # A vector near NEITHER person: must return None, and still report best score.
    stranger = unit(99)
    name, score = best_match(stranger, gallery, threshold=0.4)
    check("stranger -> None (no wrong name)", name is None, f"got {name}")
    check("stranger still reports best score for logging", score > -1.0, f"{score:.3f}")

    # Threshold boundary: build a vector with a CONTROLLED cosine to sherwin.
    # For unit s, the vector c*s + sqrt(1-c^2)*p (p ⟂ s) has cosine exactly c.
    s_axis = sherwin
    p = unit(30) - np.dot(unit(30), s_axis) * s_axis     # make p orthogonal to s
    p = p / np.linalg.norm(p)
    c_target = 0.5
    mid = c_target * s_axis + np.sqrt(1 - c_target**2) * p
    mid = mid / np.linalg.norm(mid)
    s = cosine(mid, sherwin)
    n_lo, _ = best_match(mid, gallery, threshold=0.4)          # 0.5 >= 0.4 -> accept
    n_hi, _ = best_match(mid, gallery, threshold=0.6)          # 0.5 <  0.6 -> reject
    check(f"controlled cosine={s:.3f} (~0.5): accepted at 0.4", n_lo == "sherwin")
    check(f"controlled cosine={s:.3f}: rejected at 0.6", n_hi is None)

    print("multiple views per person:")
    # Two views of the same person; a query near the SECOND view must still match
    # by name — this is the whole reason multiple embeddings are stored.
    v2 = sherwin + 0.3 * unit(41); v2 = v2 / np.linalg.norm(v2)
    gallery2 = [("sherwin", sherwin), ("sherwin", v2), ("dimitri", dimitri)]
    n, s = best_match(v2, gallery2, threshold=0.4)
    check("query near 2nd view matches by name", n == "sherwin", f"got {n} {s:.3f}")

    print("empty gallery:")
    n, s = best_match(unit(5), [], threshold=0.4)
    check("empty gallery -> None", n is None and s == -1.0)

    print("DB round-trip (temp file):")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        g = Gallery(os.path.join(d, "g.db"))
        g.enroll("Sherwin", unit(50))
        g.enroll("sherwin", unit(51))   # case-insensitive -> same person
        check("case-insensitive canonical merges", g.names() == ["sherwin"], str(g.names()))
        check("two views stored", g.count() == 2, str(g.count()))
        nm, sc = g.identify(unit(50), threshold=0.4)
        check("identify exact stored view -> sherwin", nm == "sherwin", f"{nm} {sc:.3f}")
        removed = g.forget("SHERWIN")
        check("forget removes both views (case-insensitive)", removed == 2, str(removed))
        check("gallery empty after forget", g.count() == 0)
        g.close()

    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
