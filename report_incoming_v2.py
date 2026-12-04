"""Summarize the isolated photo intake and completed feature checks in Turkish."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from prepare_dataset import sha_file


def main():
    root = Path(__file__).resolve().parent
    incoming = root/"data/incoming_v2"
    reports = incoming/"reports"
    intake = json.loads((reports/"intake_report.json").read_text(encoding="utf-8"))
    overlap = json.loads((reports/"overlap_screen_report.json").read_text(encoding="utf-8"))
    extraction = json.loads((incoming/"features/extraction_report.json").read_text(encoding="utf-8"))
    if not extraction["full_input_processed"]:
        raise AssertionError("Partial feature extraction cannot be reported as complete")
    manifest_hash = sha_file(incoming/"processed/feature_candidates.csv")
    if manifest_hash != overlap["output_manifest_sha256"] or manifest_hash != extraction["input_manifest_sha256"]:
        raise AssertionError("Feature extraction or overlap report belongs to a different manifest")
    with (incoming/"features/accepted_samples.csv").open(encoding="utf-8-sig", newline="") as handle:
        accepted = list(csv.DictReader(handle))
    with np.load(incoming/"features/features.npz", allow_pickle=False) as bundle:
        if bundle["X"].shape != (len(accepted), 52) or bundle["X"].dtype != np.float32:
            raise AssertionError("Unexpected feature array")
        if not np.isfinite(bundle["X"]).all() or (bundle["X"] < 0).any() or (bundle["X"] > 1).any():
            raise AssertionError("Invalid raw coefficients")
        if bundle["sample_id"].tolist() != [row["sample_id"] for row in accepted]:
            raise AssertionError("Feature rows and audit rows are misaligned")
        if any(row["development_split"] != "train" for row in accepted):
            raise AssertionError("Intake unexpectedly created a held-out split")
    protected = intake["v1_artifact_sha256"]
    unchanged = all(sha_file(root/name) == checksum for name, checksum in protected.items())
    if not unchanged:
        raise AssertionError("A frozen v1 artifact changed")
    ready = overlap["ready_labels"]
    counts = extraction["accepted_labels"]
    review_path = reports/"photo_overlap_visual_reviews.csv"
    visual_reviews = []
    if review_path.exists():
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            visual_reviews = list(csv.DictReader(handle))
    labels = {"neutral": "Nötr", "smile": "Gülümseme", "sad_face": "Üzgün yüz", "crying_face": "Ağlama ifadesi"}
    summary = {
        "image_files": intake["image_files"], "intake_candidate_samples": intake["candidate_samples"],
        "photo_overlap_held_samples": overlap["held_samples"], "feature_candidates": overlap["ready_samples"],
        "geometry_accepted": extraction["accepted_samples"], "geometry_rejected": extraction["rejected_samples"],
        "accepted_labels": counts, "accepted_sources": dict(Counter(row["source_id"] for row in accepted)),
        "same_photo_pairs_visually_confirmed": sum(r["decision"] == "visually_confirmed_same_photograph" for r in visual_reviews),
        "v1_frozen_artifacts_unchanged": unchanged, "new_classifier_trained": False,
        "feature_shape": [len(accepted), 52], "unknown_subject_ids": True,
        "source_expression_labels_expert_verified": False,
        "code_sha256": {name: sha_file(root/name) for name in ("prepare_incoming_v2.py", "screen_incoming_v2_overlap.py",
                        "extract_features.py", "feature_contract.py", "report_incoming_v2.py")},
    }
    lines = ["YENİ FOTOĞRAF PAKETLERİ — İŞLEME SONUCU", "",
             f"GFFD ham fotoğrafları: {intake['sources']['gffd_raw']['image_files']}",
             f"Human Emotions Tracker v5 fotoğrafları: {intake['sources']['het_v5']['image_files']}",
             f"Toplam fiziksel fotoğraf: {intake['image_files']}", "",
             "GFFD'nin CroppedAugmentedDataset.zip arşivi kullanılmadı; ham fotoğrafların türevleri bağımsız yeni veri sayılmadı.",
             "HET v5 eğitim görsellerindeki tuz-biber gürültüsü kopyaları aileler halinde birleştirildi.",
             f"İlk dört sınıflı aday havuzu: {intake['candidate_samples']} yüz/görüntü kaydı.",
             f"Eski fotoğrafın dönüştürülmüş kopyası şüphesiyle ayrıca bekletilen: {overlap['held_samples']} kayıt.",
             f"Yüz özellikleri için kontrol edilen: {overlap['ready_samples']} kayıt.",
             f"Yüz/geometri kontrolünü geçen: {extraction['accepted_samples']}; geçemeyen: {extraction['rejected_samples']}.", "",
             "Sınıf | Geometri kontrolüne giren | Kontrolü geçen"]
    lines.extend(f"{title} | {ready.get(label,0)} | {counts.get(label,0)}" for label, title in labels.items())
    lines.extend(["", "SONUÇLARIN SINIRI",
                  "Kontrolü geçmek etiketin doğru olduğunu veya oyunculuk kalitesini göstermez. Kaynak etiketleri uzman denetiminden geçmiş değildir.",
                  "GFFD'de ayrı ağlama sınıfı ve kişi/oturum kimlikleri yoktur. Genuine/Fake etiketleri eğitim hedefi yapılmadı.",
                  "Yeni adaylar yalnızca geçici eğitim havuzudur. Fotoğraflar rastgele bölünerek yeni bağımsız test ilan edilmedi.",
                  "EXIF yön bilgisi GFFD'nin işleme kopyasında uygulandı; ham dosyalara dokunulmadı.",
                  "Aynı fotoğrafın kopyaları için yapılan tarama tüm olası örtüşmeleri veya aynı kişilerin tekrarını dışlamaz.",
                  "Kaynakların beyan ettiği lisans CC BY 4.0; tekil web fotoğraflarının hak zinciri bu teknik işlemede doğrulanmadı.",
                  "Eski veri özellikleri, model dosyaları, model seçimi ve test sonuçları SHA-256 ile değişmeden doğrulandı.",
                  "Bu aşamada yeni sınıflandırıcı eğitilmedi; modelin iyileştiğine dair sonuç çıkarılmadı.", "",
                  "SONRAKİ EĞİTİMDEN ÖNCE",
                  "Önce yeni kaynak etiketlerini, özellikle ağlama/üzgün ayrımını görsel olarak denetleyin.",
                  "Ağlama sınıfı için izinli, farklı katılımcılardan, oyunculuk egzersizine uygun örnekler toplayın.",
                  "Yeni katılımcılara ait kamera pilotunu eğitimden ayrı tutun. Mevcut test eski kıyaslama sonucu olarak korunur.", "",
                  "TEKRAR ÇALIŞTIRMA (proje klasöründen PowerShell)",
                  r".\.venv-features\Scripts\python.exe prepare_incoming_v2.py",
                  r".\.venv-features\Scripts\python.exe screen_incoming_v2_overlap.py",
                  r".\.venv-features\Scripts\python.exe extract_features.py --manifest data/incoming_v2/processed/feature_candidates.csv --output data/incoming_v2/features",
                  r".\.venv-features\Scripts\python.exe report_incoming_v2.py"])
    (reports/"dataset_v2_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (reports/"dataset_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
