"""Package this local release without raw datasets or virtual environments."""
import json
import os
import zipfile
from pathlib import Path
from basic_v2_common import sha, save_json

ROOT = Path(__file__).resolve().parent


def main():
    explicit = [
        "mimik_studio.py", "studio_runtime.py", "acting_rules.py", "basic_v2_runtime.py", "basic_v2_common.py",
        "feature_contract.py", "prepare_dataset.py", "prepare_pixel_v3.py", "unpack_pixel_v3.py", "pixel_models.py",
        "train_pixel_v3.py", "verify_pixel_v3.py", "verify_studio.py", "report_pixel_v3.py", "package_studio.py",
        "build_studio_profiles.py", "plans/expression_catalog_v1.json", "rules/studio_profiles_v1.json",
        "MIMIK_STUDIO_BASLA.txt", "Mimik_Studio_Baslat.cmd", "Mimik_Studio_Kur.cmd",
        "requirements-studio.txt", "requirements-studio.lock.txt", "models/active_basic_v2.json",
        "mimik_kamera/mimik_kamera.py", "mimik_kamera/models/face_landmarker.task", "mimik_kamera/assets/Roboto.ttf",
        "data/pixel_v3/reports/new_archive_inventory.json", "data/pixel_v3/reports/pixel_preparation.json",
        "tests/test_acting_rules.py", "tests/test_studio_ui.py",
        "tests/test_github_expression_runtime.py", "github_expression_runtime.py", "analyze_reference_aus.py",
        "research_github_integrations.py", "download_github_models.py", "benchmark_github_models.py",
        "prepare_ferplus_and_label_audit.py", "verify_github_library_apis.py", "verify_github_studio.py",
        "report_github_integrations.py", "GitHub_Araclarini_Kur.cmd", "GITHUB_ARACLARI_BASLA.txt",
        "requirements-github-tools.lock.txt", "requirements-github-au.lock.txt",
        "data/ferplus_overlay/training_label_suggestions.csv", "data/ferplus_overlay/heldout_reference_only.csv",
    ]
    files = {ROOT/name for name in explicit}
    for directory in ("models/pixel_v3", "models/basic_v2_extended", "models/github", "reports/pixel_v3", "reports/studio", "reports/github_integrations", "third_party/github/sources"):
        files.update(p for p in (ROOT/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and "cache" not in p.parts and "pyfeat_cache" not in p.parts
                     and p.suffix not in (".log", ".part") and not p.name.startswith("studio_live") and p.name != "release_package.json")
    files = sorted(files)
    for path in files:
        if not path.exists() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing or invalid release artifact: {path}")
    # The portable fallback checks these native source artifacts as well.
    fallback = json.loads((ROOT/"models/basic_v2_extended/runtime.json").read_text(encoding="utf-8"))
    assert all(ROOT/name in files and sha(ROOT/name) == digest for name, digest in fallback["frozen_source_sha256"].items())
    manifest = {str(path.relative_to(ROOT)).replace("\\", "/"): {"sha256": sha(path), "bytes": path.stat().st_size} for path in files}
    archive_path = ROOT/"models/Mimik_Studio_GitHub_Paketi.zip"
    temporary = archive_path.with_suffix(".zip.part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for path in files:
            archive.write(path, "Mimik_Studio/"+str(path.relative_to(ROOT)).replace("\\", "/"))
        archive.writestr("Mimik_Studio/release_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Release archive CRC verification failed")
    os.replace(temporary, archive_path)
    result = {"archive": str(archive_path.relative_to(ROOT)), "files": len(files)+1, "bytes": archive_path.stat().st_size,
              "sha256": sha(archive_path), "crc_verified": True, "raw_media_included": False,
              "label_annotations_included": True, "virtual_environments_included": False}
    save_json(ROOT/"reports/studio/release_package.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
