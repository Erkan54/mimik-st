"""Stream the three new archives into an isolated, resumable v2 workspace."""
import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path

ARCHIVES = {"fer_folder": "archive (19).zip", "emocam": "EmoCam.v1i.multiclass.zip",
            "emotion_coco": "emotion detection.v1i.coco.zip"}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False)+"\n", encoding="utf-8")
    os.replace(temporary, path)


def unpack(root):
    base = root/"data/basic_v2"
    summary = {}
    for source_id, name in ARCHIVES.items():
        destination = (base/"raw"/source_id).resolve()
        receipt_path = base/"receipts"/(source_id+".json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else {}
        archive_path = root/name
        with zipfile.ZipFile(archive_path) as archive:
            members = [i for i in archive.infolist() if not i.is_dir()]
            for item in members:
                target = (destination/item.filename.replace("\\", "/")).resolve()
                if not target.is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
                    raise ValueError(f"Unsafe archive entry: {item.filename}")
            for index, item in enumerate(members):
                target = (destination/item.filename.replace("\\", "/")).resolve()
                cached = receipt.get(item.filename)
                if cached and target.exists() and target.stat().st_size == item.file_size and cached["crc32"] == item.CRC:
                    if hashlib.sha256(target.read_bytes()).hexdigest() != cached["sha256"]:
                        raise ValueError(f"Extracted file modified: {target}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name+".part")
                checksum = hashlib.sha256()
                with archive.open(item) as input_file, temporary.open("wb") as output_file:
                    for block in iter(lambda: input_file.read(1024*1024), b""):
                        checksum.update(block)
                        output_file.write(block)
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest() != checksum.hexdigest():
                        raise ValueError(f"Refusing to overwrite modified raw file: {target}")
                    temporary.unlink()
                else:
                    os.replace(temporary, target)
                receipt[item.filename] = {"sha256": checksum.hexdigest(), "bytes": item.file_size, "crc32": item.CRC}
                if (index+1) % 2000 == 0:
                    save(receipt_path, receipt)
                    print(f"{source_id}: {index+1}/{len(members)} files extracted", flush=True)
            save(receipt_path, receipt)
        checksum = hashlib.sha256()
        with archive_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024*1024), b""):
                checksum.update(block)
        summary[source_id] = {"archive": name, "sha256": checksum.hexdigest(), "files": len(members)}
        print(f"{source_id}: complete", flush=True)
    save(base/"reports/archive_inventory.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    unpack(Path(__file__).resolve().parent)
