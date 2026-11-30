"""TrackNet shuttle detector, run in-process with ONNX Runtime (no TensorFlow / Keras needed).

The model (TrackNetV2 architecture, trained with the TrackNetV4 repo) takes 3 consecutive frames and returns
3 heatmaps, one per frame. Preprocessing is a copy of that repo's predict.py, so results match its CSV output:
BGR -> RGB, per-frame pixel range stretched to 0..255, PIL bicubic resize to 512x288, channels first, /255.
A heatmap peak above 0.5 means "shuttle here"; the largest blob's centre is the position.

From Raj, Arjun and Wang, Lei and Gedeon, Tom TrackNetV4: Enhancing Fast Sports Object Tracking with Motion Attention Maps
"""
import os

import cv2
import numpy as np
from PIL import Image

INPUT_W, INPUT_H = 512, 288
THRESHOLD = 0.5


class TrackNet:
    def __init__(self, model_path):
        import onnxruntime as ort
        if not os.path.exists(model_path):
            raise SystemExit(
                f"TrackNet weights not found: {model_path}\n"
                "Download tracknet.onnx (see the README, 'Weights') and put it in the weights/ folder, "
                "or run with --birdie motion for the much weaker classical tracker.")
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        opts = ort.SessionOptions()
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(model_path, opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.provider = providers[0]

    @staticmethod
    def _prepare(frame_bgr):
        x = frame_bgr[..., ::-1].astype("float32")                # BGR -> RGB
        x = x - x.min()                                            # stretch this frame's range to 0..255
        top = x.max()
        if top != 0:
            x /= top
        x = (x * 255).astype("uint8")
        resized = Image.fromarray(x, "RGB").resize((INPUT_W, INPUT_H))     # PIL bicubic, same as predict.py
        return np.moveaxis(np.asarray(resized, dtype="float32"), -1, 0)

    def predict(self, frames):
        """frames: 3 consecutive BGR images. Returns 3 entries, each (x, y) in the original image's pixels or None."""
        assert len(frames) == 3, "TrackNet needs exactly 3 consecutive frames"
        batch = np.concatenate([self._prepare(f) for f in frames]).reshape(1, 9, INPUT_H, INPUT_W) / 255
        heat = self.session.run(None, {self.input_name: batch.astype("float32")})[0][0]
        wr, hr = frames[0].shape[1] / INPUT_W, frames[0].shape[0] / INPUT_H
        out = []
        for k in range(3):
            mask = ((heat[k] > THRESHOLD) * 255).astype("uint8")
            if mask.max() == 0:
                out.append(None)
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            x, y, w, h = max((cv2.boundingRect(c) for c in contours), key=lambda r: r[2] * r[3])
            out.append((int(wr * (x + w / 2)), int(hr * (y + h / 2))))
        return out
