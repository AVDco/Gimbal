"""
face_id.py -- face identity for the follow-me tracker.

YuNet (already running in follow_face.py) finds faces and 5 landmarks per
frame. This module turns one YuNet detection into an ArcFace embedding with
the same recognition model the Astro_dog vision stack uses (InsightFace
buffalo_l / w600k_r50), so the two galleries speak the same embedding space:

    YuNet row [x, y, w, h, re_x, re_y, le_x, le_y, nose_x, nose_y,
               rm_x, rm_y, lm_x, lm_y, score]
      -> 5-point similarity alignment (insightface norm_crop) -> 112x112
      -> ArcFace -> L2-normalised 512-d embedding

YuNet's landmark order (right eye, left eye, nose, right mouth, left mouth --
the subject's right, i.e. image-left first) matches the ArcFace template
order, so no reordering is needed.

Recognition runs on CUDA when a session really initialises (about 4.5 ms per
face on this PC), else on the CPU (about 18 ms).
"""
import os
import warnings

import numpy as np

# insightface's norm_crop calls a scikit-image API deprecated in 0.26; harmless.
warnings.filterwarnings("ignore", message=".*`estimate` is deprecated.*", category=FutureWarning)

MODEL_PATH = os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx")


class FaceRecognizer:
    def __init__(self, model_path=MODEL_PATH):
        if not os.path.exists(model_path):
            raise SystemExit(f"ArcFace model not found at {model_path}. It ships with InsightFace's "
                             "buffalo_l pack (python3 -c \"from insightface.app import FaceAnalysis; "
                             "FaceAnalysis(name='buffalo_l')\" downloads it).")
        from insightface.model_zoo import get_model
        from insightface.utils.face_align import norm_crop
        self._norm_crop = norm_crop
        last_exc = None
        for providers, ctx_id, label in (
                (["CUDAExecutionProvider", "CPUExecutionProvider"], 0, "CUDA"),
                (["CPUExecutionProvider"], -1, "CPU")):
            try:
                model = get_model(model_path, providers=providers)
                model.prepare(ctx_id=ctx_id)
                # A provider can be *listed* yet fail on first run: prove it works.
                model.get_feat(np.zeros((112, 112, 3), np.uint8))
                self.model = model
                self.device = model.session.get_providers()[0].replace("ExecutionProvider", "")
                return
            except Exception as exc:  # noqa: BLE001 -- fall through to the CPU
                last_exc = exc
                print(f"face_id: ArcFace on {label} unavailable: {exc}", flush=True)
        raise RuntimeError(f"ArcFace failed to initialise on CUDA and CPU: {last_exc}")

    @staticmethod
    def landmarks(yunet_row):
        return np.asarray(yunet_row[4:14], dtype=np.float32).reshape(5, 2)

    def embed(self, frame_bgr, yunet_row):
        """L2-normalised 512-d embedding for one YuNet detection."""
        aligned = self._norm_crop(frame_bgr, self.landmarks(yunet_row))
        emb = self.model.get_feat(aligned).ravel().astype(np.float32)
        n = np.linalg.norm(emb)
        return emb / n if n > 0 else emb
