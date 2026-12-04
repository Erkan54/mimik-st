"""Eight-class contracts, separate from the frozen four-class experiment."""
import csv
import hashlib
import json
import os
from pathlib import Path

LABELS = {"neutral": 0, "smile": 1, "sad_face": 2, "crying_face": 3,
          "anger": 4, "fear": 5, "disgust": 6, "surprise": 7}
NAMES = tuple(LABELS)
ALIASES = {"neutral": "neutral", "natural": "neutral", "happy": "smile", "sad": "sad_face",
           "crying": "crying_face", "angry": "anger", "anger": "anger", "fear": "fear",
           "disgust": "disgust", "disgusted": "disgust", "fearful": "fear",
           "surprise": "surprise", "surprised": "surprise"}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def protected_hashes(root):
    report = json.loads((root/"data/incoming_v2/reports/intake_report.json").read_text(encoding="utf-8"))
    return report["v1_artifact_sha256"]


def assert_frozen(root, protected):
    if not all(sha(root/name) == expected for name, expected in protected.items()):
        raise AssertionError("Frozen v1 files changed")
