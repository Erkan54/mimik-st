"""Local camera worker, pixel inference and calibrated acting measurements."""
from __future__ import annotations
import json
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QThread, Signal

from acting_rules import RuleEngine, ExerciseSession, geometry
from basic_v2_common import NAMES, sha
from basic_v2_runtime import BasicV2Classifier
from feature_contract import assess_result

ROOT = Path(__file__).resolve().parent


class PixelRuntime:
    def __init__(self, root=ROOT):
        import torch
        self.torch = torch
        self.root = Path(root).resolve()
        payload = json.loads((self.root/"models/pixel_v3/runtime.json").read_text(encoding="utf-8"))
        if payload["labels"] != list(NAMES) or payload["class_count"] != 8:
            raise ValueError("Görüntü modeli sınıfları arayüzle uyuşmuyor.")
        path = (self.root/payload["model_path"]).resolve()
        if not path.is_relative_to(self.root) or sha(path) != payload["model_sha256"]:
            raise ValueError("Görüntü modeli dosyası doğrulanamadı.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(2)
        self.model = torch.jit.load(str(path), map_location=self.device).eval()
        self.label = payload["model_label"]
        with torch.inference_mode():
            self.model(torch.zeros(1, 1, 128, 128, dtype=torch.uint8, device=self.device))

    def crop_grey(self, rgb, bounds):
        from prepare_pixel_v3 import square_face
        h, w = rgb.shape[:2]
        left, top, right, bottom = bounds
        return np.asarray(square_face(Image.fromarray(rgb), (left*w, top*h, (right-left)*w, (bottom-top)*h)).convert("L"), dtype=np.uint8)

    def predict(self, rgb, bounds):
        return self.predict_grey(self.crop_grey(rgb, bounds))

    def predict_grey(self, grey):
        tensor = self.torch.from_numpy(grey.copy())[None, None].to(self.device)
        with self.torch.inference_mode():
            probabilities = self.model(tensor)[0].float().cpu().numpy()
        if probabilities.shape != (8,) or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1., atol=1e-4):
            raise ValueError("Görüntü modeli geçerli olasılık üretmedi.")
        return probabilities


class GithubBlendRuntime(PixelRuntime):
    def __init__(self, root=ROOT, mode="github"):
        super().__init__(root)
        from github_expression_runtime import GithubExpressionModel
        config = json.loads((self.root/"models/github/runtime.json").read_text(encoding="utf-8"))
        if config["labels"] != list(NAMES) or config["class_count"] != 8:
            raise ValueError("Ek model sınıfları uyuşmuyor.")
        for filename, expected in (("models/github/selection.json", config["selection_sha256"]),
                                   ("models/github/registry.json", config["registry_sha256"]),
                                   ("models/pixel_v3/expression_pixels.ts", config["local_export_sha256"])):
            if sha(self.root/filename) != expected:
                raise ValueError("Ek model kaynak doğrulaması başarısız.")
        self.weight = float(config["local_weight"]) if mode == "github" else 0.
        if not 0 <= self.weight <= 1:
            raise ValueError("Geçersiz model birleşim ağırlığı.")
        identifier = config["external_model"] if mode == "github" else mode
        self.external = GithubExpressionModel(identifier, self.root, gpu=self.device.type == "cuda")
        self.label = f"Yerel CNN %{self.weight*100:.0f} + {self.external.label} %{(1-self.weight)*100:.0f}" if self.weight else self.external.label+" + yerel ağlama"
        self.execution_label = "GPU" if self.device.type == "cuda" and self.external.provider == "CUDAExecutionProvider" else "GPU + CPU" if self.device.type == "cuda" else "CPU"

    def predict(self, rgb, bounds):
        from github_expression_runtime import keep_local_crying
        grey = self.crop_grey(rgb, bounds)
        local = self.predict_grey(grey)
        external = keep_local_crying(self.external.predict(grey), local[None])[0]
        return self.weight*local+(1-self.weight)*external


class CameraWorker(QThread):
    frame_ready = Signal(object)
    status_changed = Signal(str)
    session_finished = Signal(object)

    def __init__(self, profiles, camera=0, model_mode="auto", parent=None):
        super().__init__(parent)
        self.profiles, self.camera, self.model_mode = profiles, camera, model_mode
        self.commands = queue.Queue()
        self.stopped = threading.Event()

    def command(self, kind, value=None):
        self.commands.put((kind, value))

    def stop(self):
        self.stopped.set()

    def run(self):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        from mimik_kamera.mimik_kamera import ensure_model, ROOT as LEGACY_ROOT, open_capture
        engine, session = RuleEngine(self.profiles), ExerciseSession()
        selected = "E016"
        intensity = 1.
        calibration = None
        reference = None
        capture = None
        try:
            self.status_changed.emit("Model hazırlanıyor…")
            pointer = json.loads((ROOT/"models/active_basic_v2.json").read_text(encoding="utf-8"))
            baseline = BasicV2Classifier.load(ROOT/pointer["runtime_path"], ROOT)
            pixel = None
            pixel_path = ROOT/"models/pixel_v3/runtime.json"
            github_path = ROOT/"models/github/runtime.json"
            use_github = self.model_mode in ("github", "emotieff_b0", "emotieff_b2", "deepface")
            if self.model_mode == "auto" and github_path.exists():
                extra = json.loads(github_path.read_text(encoding="utf-8"))
                original = json.loads(pixel_path.read_text(encoding="utf-8"))
                use_github = extra["local_weight"] < 1 and extra["validation_score"] > original["validation_score"]
            if use_github:
                try:
                    pixel = GithubBlendRuntime(mode="github" if self.model_mode == "auto" else self.model_mode)
                except Exception as error:
                    if self.model_mode != "auto":
                        raise
                    self.status_changed.emit("Ek model açılamadı; yerel modelle devam ediliyor: "+str(error))
                    pixel = PixelRuntime()
            elif self.model_mode != "geometry" and pixel_path.exists():
                use_pixel = True
                if self.model_mode == "auto":
                    pixel_meta = json.loads(pixel_path.read_text(encoding="utf-8"))
                    geometry_meta = json.loads((ROOT/"models/basic_v2_extended/selection.json").read_text(encoding="utf-8"))
                    use_pixel = pixel_meta["common_validation_macro_f1"] >= geometry_meta["validation_metrics"]["weighted_macro_f1"]
                if use_pixel:
                    pixel = PixelRuntime()
            device_label = getattr(pixel, "execution_label", "GPU" if pixel is not None and pixel.device.type == "cuda" else "CPU")
            model_label = pixel.label+" · "+device_label if pixel else "Geometrik temel model"
            model_path = ensure_model(LEGACY_ROOT/"models/face_landmarker.task")
            options = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_faces=2, output_face_blendshapes=True, output_facial_transformation_matrixes=True,
                min_face_detection_confidence=.5, min_face_presence_confidence=.5, min_tracking_confidence=.5)
            timestamp, fps, last = -1, 0., None
            with vision.FaceLandmarker.create_from_options(options) as landmarker:
                capture, frame = open_capture(self.camera, None)
                self.status_changed.emit("Kamera açık · "+model_label)
                while not self.stopped.is_set():
                    started = now = time.perf_counter()
                    while not self.commands.empty():
                        kind, value = self.commands.get_nowait()
                        if kind == "profile":
                            selected = value
                            session = ExerciseSession()
                            reference = None
                        elif kind == "intensity":
                            intensity = float(value)
                        elif kind == "gain":
                            engine.gain = float(value)
                        elif kind == "calibrate":
                            calibration = {"started": now, "samples": []}
                            reference = None
                            session = ExerciseSession()
                            engine.reset_tracking()
                        elif kind == "reference" and engine.baseline is not None and calibration is None:
                            reference = {"started": now, "samples": [], "profile": selected}
                            session = ExerciseSession()
                        elif kind == "start" and engine.baseline is not None and calibration is None and reference is None:
                            session.start(engine.by_id[selected], now)
                        elif kind == "cancel":
                            session.active = False
                        elif kind == "reset":
                            calibration = reference = None
                            engine.baseline = None
                            engine.references.clear()
                            engine.reset_tracking()
                            session = ExerciseSession()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    timestamp = max(timestamp+1, int(now*1000))
                    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                    info, vector = assess_result(result, frame.shape[1], frame.shape[0])
                    valid = info["status"] == "accepted"
                    prediction, evaluation, raw, points = None, None, None, []
                    note = "Yüzünü kameraya dönük, tamamen kadrajda tut."
                    if valid:
                        points = result.face_landmarks[info["selected_face_index"]]
                        raw = geometry(points, frame.shape[1], frame.shape[0])
                        prediction = pixel.predict(rgb, [info[k] for k in ("face_left", "face_top", "face_right", "face_bottom")]) if pixel else baseline.classify(vector)["probabilities"]
                        if calibration is not None:
                            calibration["samples"].append(raw)
                            note = f"Nötr yüzünü koru · {max(0., 3-(now-calibration['started'])):.1f} sn"
                            if now-calibration["started"] >= 3.:
                                try:
                                    engine.calibrate(calibration["samples"])
                                    self.status_changed.emit("Nötr ayarı tamam. Bir senaryo seçip başlayabilirsin.")
                                except ValueError as error:
                                    self.status_changed.emit(str(error))
                                calibration = None
                        else:
                            note = "Nötr ayarı hazır" if engine.baseline is not None else "Yüzünü gevşet ve Nötr ayarı düğmesine bas."
                        evaluation = engine.evaluate(raw, now, prediction, intensity)
                        if reference is not None and evaluation is not None:
                            reference["samples"].append(evaluation["values"])
                            note = f"Hedef mimiğini koru · {max(0., 2-(now-reference['started'])):.1f} sn"
                            if now-reference["started"] >= 2.:
                                try:
                                    engine.set_reference(reference["profile"], np.median(reference["samples"], axis=0))
                                    self.status_changed.emit("Bu oturum için kişisel mimik referansı alındı.")
                                except ValueError as error:
                                    self.status_changed.emit(str(error))
                                reference = None
                    else:
                        engine.reset_tracking()
                        calibration = reference = None
                        reasons = info["reasons"]
                        if "multiple_ambiguous_faces" in reasons:
                            note = "Kadrajda benzer büyüklükte birden fazla yüz var. Tek kişiyle çalış."
                        elif "face_too_small" in reasons:
                            note = "Yüzün küçük görünüyor. Kameraya biraz yaklaş."
                        elif "face_crosses_frame_margin" in reasons:
                            note = "Yüzünün tamamını kadrajın içine getir."
                        elif "excessive_yaw" in reasons or "excessive_roll" in reasons:
                            note = "Başını biraz düzelt ve yüzünü kameraya döndür."
                        if float(frame.mean()) < 8:
                            note = "Görüntü karanlık. Kamera kapağını ve ışığı kontrol et."
                    score = evaluation["profiles"][selected]["score"] if evaluation else None
                    phase = session.update(now, valid and engine.baseline is not None, score)
                    if phase and phase["completed"]:
                        self.session_finished.emit(phase["completed"])
                    if last is not None:
                        instant = 1/max(now-last, .001)
                        fps = instant if fps == 0 else .9*fps+.1*instant
                    last = now
                    self.frame_ready.emit({"rgb": rgb, "landmarks": points, "valid": valid, "note": note, "prediction": prediction,
                                           "rules": evaluation, "selected": selected, "phase": phase, "calibrated": engine.baseline is not None,
                                           "calibrating": calibration is not None, "referencing": reference is not None,
                                           "model_label": model_label, "fps": fps, "hold_seconds": session.hold_seconds})
                    delay = .04-(time.perf_counter()-started)
                    if delay > 0:
                        self.stopped.wait(delay)
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError("Kamera bağlantısı kesildi.")
        except Exception as error:
            self.status_changed.emit(f"Kamera başlatılamadı: {error}")
        finally:
            if capture is not None:
                capture.release()
