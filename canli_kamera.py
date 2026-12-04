"""Live local camera: frozen expression classifier and calibrated movement coach."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from PIL import ImageDraw, ImageFont
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from camera_classifier import CameraClassifier, TITLES
from feature_contract import FEATURE_NAMES, assess_result
from mimik_kamera import mimik_kamera as ui

ROOT = Path(__file__).resolve().parent
TITLE = "Mimik Kamera - Canli Model Testi"
MESSAGES = {"no_face": "Yüzünü kameraya çevir; ışığı ve kamera kapağını kontrol et.",
            "face_too_small": "Kameraya biraz yaklaş.",
            "face_crosses_frame_margin": "Yüzünün tamamı kadrajda olsun.",
            "excessive_yaw": "Yüzünü kameraya doğru çevir.",
            "excessive_roll": "Başını düz tut.",
            "multiple_ambiguous_faces": "Kamera karşısında tek kişi olsun.",
            "primary_face_off_center": "Yüzünü kadrajın ortasına getir."}


def render_prediction(canvas, prediction, fonts, titles=TITLES):
    draw = ImageDraw.Draw(canvas)
    top = 510 if len(titles) > 4 else 540
    draw.rounded_rectangle((20, top, 800, 640), radius=12, fill="#132536")
    title = "Yüz bekleniyor" if prediction is None else (
        "Kararsız" if prediction["uncertain"] else titles[prediction["index"]])
    draw.text((34, top+8), f"Model tahmini: {title}", font=fonts[20], fill="#54dec4")
    for index, label in enumerate(titles):
        x = 34+(index % 4)*190
        y = (top+39+(index//4)*27) if len(titles) > 4 else 578
        text = "—" if prediction is None else f"%{100*prediction['probabilities'][index]:.0f}"
        draw.text((x, y), f"{label}: {text}", font=fonts[16], fill="#e8eef5")
    draw.text((34, 607), "Deneysel model · Hedef benzerliği sağ panelde · Kamera kaydı yapılmaz",
              font=fonts[16], fill="#a5b2c2")


MESH_MODES = ("Kapalı", "Az", "Orta", "Tüm noktalar", "Noktalar + ağ")
MESH_BUTTON = (810, 12, 1045, 49)


def render_face_mesh(canvas, result, frame, mode=4):
    if not result.face_landmarks or mode == 0:
        return
    height, width = frame.shape[:2]
    scale = min(780/width, 555/height, 1.0)
    preview_width, preview_height = round(width*scale), round(height*scale)
    offset_x = 20+(780-preview_width)//2
    offset_y = 84+(555-preview_height)//2
    points = [(offset_x+(1-p.x)*preview_width, offset_y+p.y*preview_height)
              for p in result.face_landmarks[0]]
    draw = ImageDraw.Draw(canvas)
    for a, b in (mp.solutions.face_mesh.FACEMESH_TESSELATION if mode == 4 else ()):
        draw.line((points[a], points[b]), fill="#32796e", width=1)
    for a, b in (mp.solutions.face_mesh.FACEMESH_CONTOURS if mode == 4 else ()):
        draw.line((points[a], points[b]), fill="#54dec4", width=1)
    indexes = range(len(points)) if mode >= 3 else (
        sorted({i for edge in mp.solutions.face_mesh.FACEMESH_CONTOURS for i in edge}) if mode == 2
        else (33, 133, 362, 263, 70, 300, 1, 61, 291, 0, 17))
    for index in indexes:
        x, y = points[index]
        draw.ellipse((x-1, y-1, x+1, y+1), fill="#9fffee")


def mesh_button_click(event, x, y, flags, state):
    left, top, right, bottom = MESH_BUTTON
    if event == cv2.EVENT_LBUTTONUP and left <= x <= right and top <= y <= bottom:
        state["mode"] = (state["mode"]-1) % len(MESH_MODES)


def render_mesh_button(canvas, state, font):
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(MESH_BUTTON, radius=8, fill="#254356", outline="#54dec4")
    draw.text((820, 20), f"Noktalar: {MESH_MODES[state['mode']]}  [N]", font=font, fill="#e8eef5")


def run(args):
    if args.model_version == 2:
        from basic_v2_runtime import BasicV2Classifier
        active = ROOT/"models/active_basic_v2.json"
        if active.exists():
            from basic_v2_common import sha
            pointer = json.loads(active.read_text(encoding="utf-8"))
            runtime_path = (ROOT/pointer["runtime_path"]).resolve()
            if not runtime_path.is_relative_to(ROOT) or sha(runtime_path) != pointer["runtime_sha256"]:
                raise ValueError("Active v2 model checksum mismatch")
        else:
            runtime_path = ROOT/"models/basic_v2/runtime.json"
        classifier = BasicV2Classifier.load(runtime_path, ROOT)
    else:
        classifier = CameraClassifier.load(ROOT/"models/camera_runtime/classifier.json", ROOT)
    model_path = ui.ensure_model(ui.ROOT/"models/face_landmarker.task")
    if classifier.landmarker_sha256 != ui.MODEL_SHA256:
        raise ValueError("Camera classifier uses a different face feature model")
    fonts = {size: ImageFont.truetype(str(ui.ROOT/"assets/Roboto.ttf"), size)
             for size in (16, 18, 20, 26, 28, 68)}
    feature_indexes = [FEATURE_NAMES.index(name) for name in ui.FEATURES]
    coach = ui.Coach()
    mesh_state = {"mode": 4}
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True,
        min_face_detection_confidence=.5, min_face_presence_confidence=.5, min_tracking_confidence=.5)
    capture = None
    opened = False
    processed = faces = accepted = 0
    timestamp = -1
    fps = 0.0
    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            capture, frame = ui.open_capture(args.camera, None)
            if not args.headless:
                cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(TITLE, 1200, 720)
                cv2.setMouseCallback(TITLE, mesh_button_click, mesh_state)
                opened = True
            while True:
                now = time.perf_counter()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = max(timestamp+1, int(now*1000))
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                info, vector = assess_result(result, frame.shape[1], frame.shape[0])
                suitable = info["status"] == "accepted"
                prediction = classifier.classify(vector) if suitable else None
                coach.update(vector[feature_indexes] if suitable else None, now)
                status = "Yüz bulundu" if suitable else MESSAGES.get(info["reasons"][0], "Yüzünü kameraya doğru düz tut.")
                processed += 1
                faces += bool(result.face_landmarks)
                accepted += suitable
                if not args.headless:
                    selected = info.get("selected_face_index")
                    display = SimpleNamespace(face_landmarks=[] if selected is None else [result.face_landmarks[selected]])
                    canvas = ui.render(frame, display, coach, suitable, status, fps, fonts, now)
                    if mesh_state["mode"] == 0:
                        # Legacy renderer draws eleven markers; cover its preview
                        # with the clean camera frame when markers are disabled.
                        from PIL import Image
                        preview = Image.fromarray(cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB))
                        preview.thumbnail((780, 555))
                        canvas.paste(preview, (20+(780-preview.width)//2, 84+(555-preview.height)//2))
                    render_face_mesh(canvas, display, frame, mesh_state["mode"])
                    render_prediction(canvas, prediction, fonts, getattr(classifier, "titles", TITLES))
                    render_mesh_button(canvas, mesh_state, fonts[16])
                    cv2.imshow(TITLE, cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
                    key = cv2.waitKey(1) & 0xFF
                    if processed == 1:
                        print(json.dumps({"camera_window_open": True, "camera_index": args.camera,
                                          "model": classifier.name, "recording": False}), flush=True)
                    if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key in map(ord, "1234"):
                        coach.mode = int(chr(key))
                    if key in (ord("n"), ord("N")):
                        mesh_state["mode"] = (mesh_state["mode"]-1) % len(MESH_MODES)
                    if key in map(ord, "cCrR"):
                        if suitable:
                            coach.start_recording("neutral" if key in map(ord, "cC") else "reference", now)
                        else:
                            coach.set_notice(status, now)
                if args.max_frames and processed >= args.max_frames:
                    break
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("Kamera görüntüsü kesildi. Pencereyi yeniden aç.")
                instant = 1/max(time.perf_counter()-now, .001)
                fps = instant if fps == 0 else .9*fps+.1*instant
    finally:
        if capture is not None:
            capture.release()
        if opened:
            cv2.destroyAllWindows()
    print(json.dumps({"processed_frames": processed, "face_frames": faces, "quality_accepted_frames": accepted,
                      "classifier": classifier.name, "recording": False}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--model-version", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.camera < 0 or args.max_frames < 0:
        parser.error("Kamera numarası ve kare sınırı negatif olamaz.")
    try:
        run(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Kamera testi durdu: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
