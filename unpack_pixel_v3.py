"""Extract new camera-compatible sources; inventory non-image/duplicate packages."""
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from basic_v2_common import save_json, sha


def main():
    root = Path(__file__).resolve().parent
    base = root/"data/pixel_v3"
    sources = {"fer_csv": "archive (20).zip", "phone_faces": "Emotion Detection Dataset.zip"}
    inventory = {}
    for source, filename in sources.items():
        directory = (base/"raw"/source).resolve()
        receipt_path = base/"receipts"/(source+".json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
        with zipfile.ZipFile(root/filename) as archive:
            files = [i for i in archive.infolist() if not i.is_dir()]
            for item in files:
                target = (directory/item.filename.replace("\\", "/")).resolve()
                if not target.is_relative_to(directory):
                    raise ValueError("Unsafe ZIP entry")
            for index, item in enumerate(files):
                target = (directory/item.filename.replace("\\", "/")).resolve()
                if target.exists() and item.filename in receipt:
                    if target.stat().st_size != item.file_size or sha(target) != receipt[item.filename]["sha256"]:
                        raise ValueError("Previously extracted raw file changed")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name+".part")
                checksum = hashlib.sha256()
                with archive.open(item) as src, temporary.open("wb") as dst:
                    for block in iter(lambda: src.read(1024*1024), b""):
                        checksum.update(block)
                        dst.write(block)
                if target.exists() and sha(target) != checksum.hexdigest():
                    raise ValueError("Refusing to overwrite changed raw file")
                os.replace(temporary, target)
                receipt[item.filename] = {"sha256": checksum.hexdigest(), "bytes": item.file_size}
                if (index+1) % 2000 == 0:
                    save_json(receipt_path, receipt)
                    print(f"{source}: {index+1}/{len(files)} extracted", flush=True)
            save_json(receipt_path, receipt)
        inventory[source] = {"archive": filename, "files": len(files), "sha256": sha(root/filename), "status": "extracted"}
    for source, filename, reason in (("eeg", "archive (22).zip", "EEG/physiological signals; not camera face images"),
                                     ("fer_jpeg", "archive (23).zip", "FER JPEG copies; pixel-level deduplication against FER CSV before use")):
        with zipfile.ZipFile(root/filename) as archive:
            count = sum(not i.is_dir() for i in archive.infolist())
        inventory[source] = {"archive": filename, "files": count, "sha256": sha(root/filename), "note": reason}
    save_json(base/"reports/new_archive_inventory.json", inventory)
    print(json.dumps(inventory), flush=True)


if __name__ == "__main__":
    main()
