"""OpenCV kamera görüntüsü üzerinde MediaPipe ile yüz hareketi denemesi."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
WINDOW_TITLE = "Mimik Kamera"

FEATURES = (
    "mouthSmileLeft", "mouthSmileRight", "mouthPucker",
    "mouthFrownLeft", "mouthFrownRight", "browInnerUp",
    "browDownLeft", "browDownRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawOpen", "mouthFunnel",
    "cheekSquintLeft", "cheekSquintRight",
)
PRESETS = {
    1: ("Gülümseme", {"mouthSmileLeft": 0.60, "mouthSmileRight": 0.60,
                       "cheekSquintLeft": 0.12, "cheekSquintRight": 0.12}),
    2: ("Dudak büzme", {"mouthPucker": 0.65}),
    3: ("Kaş kaldırma", {"browInnerUp": 0.65}),
}
# Hedefler ilk kamera denemesi için elle seçilmiştir.
# Puan, yüz hareketlerinin bu hedeflere benzerliğini gösterir.
GROUPS = (
    ((0, 1), "Ağız köşelerini biraz yukarı kaldır.", "Gülümsemeni biraz gevşet."),
    ((2,), "Dudaklarını biraz daha büz.", "Dudak büzmeyi biraz azalt."),
    ((3, 4), "Ağız köşelerini biraz aşağı indir.", "Ağız köşelerini biraz gevşet."),
    ((5,), "Kaşlarının iç kısmını biraz kaldır.", "Kaşlarının iç kısmını biraz indir."),
    ((6, 7), "Kaşlarını biraz daha çat.", "Kaşlarını biraz gevşet."),
    ((8, 9), "Gözlerini biraz kıs.", "Gözlerini kısmayı biraz azalt."),
    ((10, 11), "Gözlerini biraz daha aç.", "Gözlerini açmayı biraz azalt."),
    ((12,), "Çeneni biraz daha aç.", "Çeneni biraz kapat."),
    ((13,), "Dudaklarını hafifçe öne uzat.", "Dudaklarını öne uzatmayı azalt."),
    ((14, 15), "Yanaklarını hafifçe yukarı kaldır.", "Yanaklarını biraz gevşet."),
)


def ensure_model(path: Path) -> Path:
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Yüz hareketi modeli Google arşivinden indiriliyor…", flush=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            with urlopen(MODEL_URL, timeout=45) as response:
                shutil.copyfileobj(response, output)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != MODEL_SHA256:
            raise RuntimeError("Model dosyasının bütünlük kontrolü başarısız. Programı tekrar aç.")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


class Coach:
    def __init__(self):
        self.mode = 1
        self.baseline = None
        self.reference = None
        self.smoothed = None
        self.recording = None
        self.recording_start = 0.0
        self.samples = []
        self.notice = "Yüzünü gevşet ve C ile nötr ayarını başlat."
        self.notice_until = 0.0

    def start_recording(self, kind, now):
        if kind == "reference" and self.baseline is None:
            self.set_notice("Önce C ile nötr yüzünü kaydet.", now)
            return
        self.recording = kind
        self.recording_start = now
        self.samples = []

    def set_notice(self, message, now):
        self.notice = message
        self.notice_until = now + 4.0

    def update(self, values, now):
        if values is None:
            self.smoothed = None
            if self.recording is not None:
                self.recording = None
                self.samples = []
                self.set_notice("Kayıt durdu. Yüzünü kameraya çevirip yeniden dene.", now)
            return
        if self.smoothed is None:
            self.smoothed = values.copy()
        else:
            self.smoothed = 0.30 * values + 0.70 * self.smoothed
        if self.recording is None:
            return
        elapsed = now - self.recording_start
        if elapsed < 2.0:
            return
        self.samples.append(values.copy())
        if elapsed < 3.5:
            return
        kind = self.recording
        self.recording = None
        if len(self.samples) < 5:
            self.set_notice("Örnek sayısı az kaldı. Daha aydınlıkta tekrar dene.", now)
            return
        captured = np.median(self.samples, axis=0)
        self.samples = []
        if kind == "neutral":
            self.baseline = captured
            self.set_notice("Nötr ayarı tamam. Şimdi seçili hareketi yap.", now)
        else:
            target = captured - self.baseline
            if np.linalg.norm(target) < 0.15:
                self.set_notice("Referans nötr yüze çok yakın. Daha belirgin bir mimik yap.", now)
                return
            self.reference = target
            self.mode = 4
            self.set_notice("Referans kaydedildi. Yüzünü gevşet, sonra mimiği tekrar yap.", now)

    def target(self):
        if self.mode == 4:
            return self.reference
        preset = PRESETS[self.mode][1]
        return np.array([preset.get(name, 0.0) for name in FEATURES], dtype=float)

    def evaluate(self):
        if self.smoothed is None:
            return None, "Yüzünü kameraya çevir."
        if self.baseline is None:
            return None, "C tuşuna bas. Nötr yüzünü birkaç saniye koru."
        target = self.target()
        if target is None:
            return None, "Denemek istediğin mimiği göster ve R ile referans kaydet."
        difference = target - (self.smoothed - self.baseline)
        distance = float(np.linalg.norm(difference))
        target_size = max(float(np.linalg.norm(target)), 0.15)
        score = float(np.clip(100.0 * (1.0 - distance / target_size), 0.0, 100.0))
        if score >= 85.0:
            return score, "Hedefe yakınsın. Mimiği birkaç saniye koru."
        group = max(GROUPS, key=lambda item: float(np.mean(np.abs(difference[list(item[0])]))))
        signed_error = float(np.mean(difference[list(group[0])]))
        return score, group[1] if signed_error > 0 else group[2]

    def recording_hint(self, now):
        if self.recording is None:
            return self.notice if now < self.notice_until else None
        name = "Nötr yüz" if self.recording == "neutral" else "Hedef mimik"
        elapsed = now - self.recording_start
        if elapsed < 2.0:
            return f"{name} için hazırlan. {math.ceil(2.0 - elapsed)}"
        return f"{name} kaydediliyor. Mimiği sabit tut."


def face_quality(result):
    if not result.face_landmarks or not result.face_blendshapes:
        return False, "Yüz aranıyor"
    points = result.face_landmarks[0]
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    if min(xs) < 0.01 or max(xs) > 0.99 or min(ys) < 0.01 or max(ys) > 0.99:
        return False, "Yüzünün tamamı kadrajda olsun"
    if max(xs) - min(xs) < 0.18:
        return False, "Kameraya biraz yaklaş"
    if result.facial_transformation_matrixes:
        rotation = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
        yaw = math.degrees(math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0])))
        roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
        if abs(yaw) > 30 or abs(roll) > 30:
            return False, "Yüzünü kameraya doğru düz tut"
    return True, "Yüz bulundu"


def open_capture(camera_index, video_path):
    if video_path is not None:
        capture = cv2.VideoCapture(str(video_path))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError("Video açılamadı. Dosya yolunu ve video biçimini kontrol et.")
        return capture, frame
    backends = [cv2.CAP_ANY]
    if sys.platform == "win32":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        capture = cv2.VideoCapture(camera_index, backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            for _ in range(10):
                ok, frame = capture.read()
                if ok and frame is not None:
                    return capture, frame
                time.sleep(0.05)
        capture.release()
    raise RuntimeError(
        "Kamera açılamadı. Diğer kamera uygulamalarını kapat, Windows kamera iznini kontrol et. "
        "İkinci kamera için python mimik_kamera.py --camera 1 komutunu dene."
    )


def draw_wrapped(draw, text, position, font, color, width, line_height):
    x, y = position
    line = ""
    for word in text.split():
        candidate = (line + " " + word).strip()
        if draw.textlength(candidate, font=font) > width and line:
            draw.text((x, y), line, font=font, fill=color)
            y += line_height
            line = word
        else:
            line = candidate
    draw.text((x, y), line, font=font, fill=color)


def render(frame, result, coach, suitable, status, fps, fonts, now):
    canvas = Image.new("RGB", (1200, 720), "#101722")
    draw = ImageDraw.Draw(canvas)
    text_color = "#e8eef5"
    muted = "#a5b2c2"
    accent = "#54dec4"
    draw.text((22, 14), "Mimik kamera testi", font=fonts[28], fill=text_color)
    draw.text((24, 51), status, font=fonts[18], fill=accent if suitable else "#ffcc85")
    draw.text((1060, 24), f"{fps:.0f} FPS", font=fonts[18], fill=muted)

    preview = Image.fromarray(cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB))
    preview.thumbnail((780, 555))
    offset_x = 20 + (780 - preview.width) // 2
    offset_y = 84 + (555 - preview.height) // 2
    canvas.paste(preview, (offset_x, offset_y))
    if result.face_landmarks:
        for index in (33, 133, 362, 263, 70, 300, 1, 61, 291, 0, 17):
            point = result.face_landmarks[0][index]
            x = offset_x + (1.0 - point.x) * preview.width
            y = offset_y + point.y * preview.height
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=accent)

    draw.rounded_rectangle((815, 84, 1180, 638), radius=16, fill="#1a2636")
    mode_name = "Kendi referansın" if coach.mode == 4 else PRESETS[coach.mode][0]
    draw.text((838, 107), mode_name, font=fonts[26], fill=text_color)
    score, feedback = coach.evaluate()
    if coach.recording is not None:
        score = None
    score_text = "—" if score is None else f"{score:.0f}"
    draw.text((837, 148), score_text, font=fonts[68], fill=accent)
    draw.text((970, 185), "/ 100", font=fonts[26], fill=muted)
    draw.text((840, 238), "Hedefe benzerlik", font=fonts[18], fill=muted)
    hint = coach.recording_hint(now) or feedback
    if not suitable:
        hint = status
    draw_wrapped(draw, hint, (840, 278), fonts[20], text_color, 310, 27)

    draw.text((840, 379), "Hareket ölçümleri", font=fonts[18], fill=muted)
    metrics = [("Gülümseme", (0, 1)), ("Dudak büzme", (2,)),
               ("Kaş içi kaldırma", (5,)), ("Ağız köşesi aşağı", (3, 4))]
    for row, (label, indices) in enumerate(metrics):
        y = 414 + row * 45
        value = None if coach.smoothed is None else float(np.mean(coach.smoothed[list(indices)]))
        draw.text((840, y), label, font=fonts[16], fill=text_color)
        number = "—" if value is None else str(round(100 * value))
        draw.text((1121, y), number, font=fonts[16], fill=muted)
        draw.rounded_rectangle((840, y + 25, 1154, y + 31), radius=3, fill="#344254")
        if value is not None and value > 0.005:
            draw.rounded_rectangle((840, y + 25, 840 + 314 * value, y + 31), radius=3, fill=accent)
    draw.text((840, 605), "Deneysel hareket hedefleri", font=fonts[16], fill=muted)
    draw.text((24, 657), "1  Gülümseme     2  Dudak büzme     3  Kaş     4  Referans", font=fonts[18], fill=text_color)
    draw.text((24, 689), "C  Nötr ayarı     R  Hedef kaydı     Q / Esc  Çıkış", font=fonts[18], fill=muted)
    return canvas


def run(args):
    model_path = ensure_model(ROOT / "models" / "face_landmarker.task")
    if args.prepare_model:
        print("Model hazır.")
        return 0
    fonts = {size: ImageFont.truetype(str(ROOT / "assets" / "Roboto.ttf"), size)
             for size in (16, 18, 20, 26, 28, 68)}
    coach = Coach()
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
        running_mode=vision.RunningMode.IMAGE if args.image else vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    capture = None
    window_opened = False
    processed = 0
    faces = 0
    suitable_count = 0
    durations = deque(maxlen=300)
    last_timestamp = -1
    last_canvas = None
    last_result = None
    headless = args.headless or args.image is not None
    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            if args.image:
                frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise RuntimeError("Fotoğraf okunamadı. Dosya yolunu kontrol et.")
            else:
                capture, frame = open_capture(args.camera, args.video)
            if not headless:
                cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_TITLE, 1200, 720)
                window_opened = True
            fps = 0.0
            while True:
                cycle_start = time.perf_counter()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp = max(last_timestamp + 1, int(cycle_start * 1000))
                last_timestamp = timestamp
                if args.image:
                    result = landmarker.detect(image)
                else:
                    result = landmarker.detect_for_video(image, timestamp)
                durations.append((time.perf_counter() - cycle_start) * 1000)
                suitable, status = face_quality(result)
                values = None
                if result.face_blendshapes:
                    faces += 1
                if suitable:
                    coefficients = {item.category_name: float(item.score) for item in result.face_blendshapes[0]}
                    values = np.array([coefficients[name] for name in FEATURES])
                    suitable_count += 1
                coach.update(values, cycle_start)
                processed += 1
                last_result = result
                if not headless or args.preview:
                    last_canvas = render(frame, result, coach, suitable, status, fps, fonts, cycle_start)
                key = -1
                if not headless:
                    cv2.imshow(WINDOW_TITLE, cv2.cvtColor(np.asarray(last_canvas), cv2.COLOR_RGB2BGR))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                        coach.mode = int(chr(key))
                    if key in (ord("c"), ord("C"), ord("r"), ord("R")):
                        if suitable:
                            kind = "neutral" if key in (ord("c"), ord("C")) else "reference"
                            coach.start_recording(kind, cycle_start)
                        else:
                            coach.set_notice(status, cycle_start)
                if args.image or (args.max_frames and processed >= args.max_frames):
                    break
                ok, next_frame = capture.read()
                if not ok or next_frame is None:
                    if args.video:
                        break
                    raise RuntimeError("Kamera görüntüsü kesildi. Bağlantıyı kontrol edip programı yeniden aç.")
                frame = next_frame
                current_fps = 1.0 / max(time.perf_counter() - cycle_start, 0.001)
                fps = current_fps if fps == 0 else 0.90 * fps + 0.10 * current_fps
    finally:
        if capture is not None:
            capture.release()
        if window_opened:
            cv2.destroyAllWindows()
    if args.preview and last_canvas is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        last_canvas.save(args.preview)
    summary = {
        "islenen_kare": processed,
        "yuz_bulunan_kare": faces,
        "mimik_icin_uygun_kare": suitable_count,
        "son_yuz_noktasi_sayisi": len(last_result.face_landmarks[0]) if last_result and last_result.face_landmarks else 0,
        "son_hareket_katsayisi_sayisi": len(last_result.face_blendshapes[0]) if last_result and last_result.face_blendshapes else 0,
        "medyan_model_suresi_ms": round(statistics.median(durations), 2) if durations else None,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description="Python kamera ile yüz hareketlerini dene.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, default=0, help="Kamera numarası, varsayılan 0")
    inputs.add_argument("--video", type=Path, help="Kamera yerine video dosyası")
    inputs.add_argument("--image", type=Path, help="Tek fotoğraf üzerinde görüntüleme penceresi açmadan test")
    parser.add_argument("--prepare-model", action="store_true", help="Modeli indir ve çık")
    parser.add_argument("--headless", action="store_true", help="Görüntüleme penceresi açmadan işle")
    parser.add_argument("--max-frames", type=int, default=0, help="İşlenecek kare sayısı, 0 ile sınırsız")
    parser.add_argument("--preview", type=Path, help="Son görüntüyü belirtilen PNG/JPEG dosyasına kaydet")
    args = parser.parse_args()
    if args.camera < 0 or args.max_frames < 0:
        parser.error("Kamera ve kare sayısı sıfırdan küçük olamaz.")
    try:
        return run(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Program durdu. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
