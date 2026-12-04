"""Bounded Studio integration checks; saves numbers, never camera frames.

--replay exercises calibration and a full scenario using one existing training
photo. It checks software integration, not expression recognition accuracy.
--camera checks a physical camera for 30 frames without recording its images.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


def replay_frame():
    with (ROOT/"data/basic_v2/features/accepted_samples.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = next(r for r in rows if r["development_split"] == "train" and r["label"] == "neutral"
               and abs(float(r["yaw_degrees"])) < 8 and abs(float(r["pitch_degrees"])) < 12
               and float(r["face_width_pixels"]) >= 100)
    with Image.open(ROOT/row["image_path"]) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    box = tuple(round(float(row[k])) for k in ("roi_left", "roi_top", "roi_right", "roi_bottom"))
    image = image.crop(box)
    image.thumbnail((400, 410), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (640, 480), (70, 70, 70))
    canvas.paste(image, ((640-image.width)//2, (480-image.height)//2))
    return np.asarray(canvas)[:, :, ::-1].copy(), row["sample_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--camera", action="store_true")
    group.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from mimik_studio import StudioWindow, STYLE
    from studio_runtime import CameraWorker
    from basic_v2_common import save_json
    from mimik_kamera import mimik_kamera as camera_module

    report = {"mode": "physical_camera" if args.camera else "training_photo_replay", "frames": 0,
              "valid_face_frames": 0, "calibration_passed": False, "scenario_completed": False,
              "all_40_evaluated": False, "camera_frames_saved": 0, "statuses": []}
    if args.replay:
        frame, sample = replay_frame()
        report["replay_training_sample"] = sample

        class ReplayCapture:
            def read(self): return True, frame.copy()
            def release(self): report["capture_released"] = True

        camera_module.open_capture = lambda *args: (ReplayCapture(), frame.copy())

    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = StudioWindow(preview=True)
    worker = CameraWorker(window.profiles, model_mode="auto", parent=window)
    window.worker = worker
    worker.frame_ready.connect(window.on_frame)
    worker.status_changed.connect(window.status.setText)
    worker.status_changed.connect(lambda message: report["statuses"].append(message))
    worker.session_finished.connect(window.on_session)
    worker.finished.connect(window.on_stopped)
    worker.finished.connect(app.quit)
    calibrated_requested, started = False, False
    rates = []
    start = time.perf_counter()

    def inspect(data):
        nonlocal calibrated_requested, started
        report["frames"] += 1
        report["valid_face_frames"] += int(data["valid"])
        report["model_label"] = data["model_label"]
        report["last_camera_note"] = data["note"]
        if report["frames"] > 5:
            rates.append(data["fps"])
        if args.camera:
            if report["frames"] >= 30:
                worker.stop()
            return
        if data["valid"] and not calibrated_requested:
            worker.command("calibrate")
            calibrated_requested = True
        if data["calibrated"] and not data["calibrating"]:
            report["calibration_passed"] = True
            report["all_40_evaluated"] = len(data["rules"]["profiles"]) == 40
            report["catalog_scores_visible"] = all("/100" in item.text() for item in window.catalog_scores.values())
            report["model_bars_present"] = len(window.class_bars) == 8
            if not started:
                worker.command("start")
                started = True
        if window.sessions:
            report["scenario_completed"] = True
            report["session_result"] = window.sessions[-1]
            worker.stop()

    worker.frame_ready.connect(inspect)
    def timeout():
        report["timed_out"] = True
        worker.stop()
    QTimer.singleShot(45000, timeout)
    worker.start()
    worker.command("profile", "E016")
    app.exec()
    worker.wait(5000)
    report["elapsed_seconds"] = round(time.perf_counter()-start, 2)
    report["mean_reported_fps"] = round(float(np.mean(rates)), 2) if rates else None
    report["passed"] = bool(report["frames"] >= 30 and not report.get("timed_out") and
                            (args.camera or (report["calibration_passed"] and report["scenario_completed"] and report["all_40_evaluated"])))
    report["camera_accuracy_validated"] = False
    filename = "camera_smoke.json" if args.camera else "replay_smoke.json"
    save_json(ROOT/"reports/studio"/filename, report)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    window.close()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
