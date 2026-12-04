"""Offline Py-Feat analysis of a user-selected reference photo; outputs numbers."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT/"models/github/pyfeat_cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
NAMES = {"AU01":"Kaş içini kaldırma", "AU02":"Kaş dışını kaldırma", "AU04":"Kaş çatma", "AU05":"Üst göz kapağını kaldırma",
         "AU06":"Yanak kaldırma", "AU07":"Göz kapağı gerilimi", "AU09":"Burun kırıştırma", "AU10":"Üst dudağı kaldırma",
         "AU11":"Burun–dudak çizgisi", "AU12":"Ağız köşesini kaldırma", "AU14":"Gamze / köşe gerilimi", "AU15":"Ağız köşesini indirme",
         "AU17":"Çene ucu kaldırma", "AU20":"Dudakları yatay germe", "AU23":"Dudak gerilimi", "AU24":"Dudak sıkma",
         "AU25":"Dudakları ayırma", "AU26":"Çeneyi açma", "AU28":"Dudakları içeri çekme", "AU43":"Gözleri kapama"}


def analyze(image_path, output):
    started = time.perf_counter()
    from feat import Detectorv1
    import torch
    import numpy as np
    from basic_v2_common import save_json, sha
    torch.set_num_threads(4)
    model = Detectorv1(face_model="retinaface", landmark_model="mobilefacenet", au_model="xgb",
                       emotion_model=None, identity_model=None, gaze_model=None, device="cpu")
    result = model.detect([str(image_path)], data_type="image", batch_size=1, num_workers=0, progress_bar=False)
    columns = [str(c) for c in result.columns if str(c) in NAMES]
    if not columns:
        raise ValueError("Referans fotoğrafında yüz hareketleri ölçülemedi.")
    valid = result.dropna(subset=columns)
    if valid.empty:
        raise ValueError("Fotoğrafta yeterince belirgin bir yüz bulunamadı.")
    if len(valid) != 1:
        raise ValueError("Referans için tek yüz içeren bir fotoğraf seç.")
    values = valid.iloc[0]
    movements = [{"au": name, "name_tr": NAMES[name], "probability": float(values[name])} for name in columns]
    if not all(np.isfinite(m["probability"]) and 0 <= m["probability"] <= 1 for m in movements):
        raise ValueError("AU modeli geçerli olasılık üretmedi.")
    report = {"passed":True, "image_path":str(image_path), "image_sha256":sha(image_path), "faces":1,
              "model":"Py-Feat 2.1.5 / Detectorv1 XGBoost AU", "identity_model":None,"gaze_model":None,"emotion_model":None,
              "movements":movements,"seconds":round(time.perf_counter()-started,2),
              "interpretation":"AU presence estimates; these are neither FACS intensity measurements nor acting grades.",
              "source":"https://github.com/cosanlab/py-feat", "photo_uploaded":False,"photo_copied":False}
    save_json(output,report)
    print(json.dumps({"report":str(output),"action_units":len(movements),"seconds":report["seconds"]}),flush=True)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    analyze(args.image.resolve(),args.output.resolve())
