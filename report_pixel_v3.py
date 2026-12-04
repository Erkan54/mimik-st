"""Render fixed evaluation results and a Turkish release note; no model selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def main():
    output = ROOT/"reports/pixel_v3"
    evaluation = load("reports/pixel_v3/evaluation_report.json")
    selection = load("models/pixel_v3/selection.json")
    prepared = load("data/pixel_v3/reports/pixel_preparation.json")
    metrics = evaluation["test_metrics"]
    names = ("Nötr", "Gülümseme", "Üzgün", "Ağlama", "Kızgınlık", "Korku", "Tiksinme", "Şaşkınlık")
    cm = np.asarray(metrics["confusion_matrix"])
    normalized = cm/cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    heat = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for row in range(8):
        for col in range(8):
            ax.text(col, row, f"{cm[row,col]}\n%{100*normalized[row,col]:.0f}", ha="center", va="center",
                    color="white" if normalized[row,col] > .5 else "#20324a", fontsize=9)
    ax.set(xticks=range(8), yticks=range(8), xticklabels=names, yticklabels=names,
           xlabel="Tahmin", ylabel="Kaynak etiketi", title="Görüntü modeli V3 · 10.106 test örneği\nHam sayılar ve satır içi yüzdeler")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.colorbar(heat, ax=ax, label="Satır içindeki oran")
    fig.tight_layout()
    fig.savefig(output/"confusion_matrix.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for arch, title in (("resnet18", "ResNet18"), ("mobilenet_v3_small", "MobileNet V3 Small")):
        history = load(f"reports/pixel_v3/{arch}_history.json")
        axes[0].plot([r["epoch"] for r in history], [r["validation_macro_f1"] for r in history], marker=".", label=title)
        axes[1].plot([r["epoch"] for r in history], [r["common_validation_macro_f1"] for r in history], marker=".", label=title)
    for ax, title in zip(axes, ("Tüm doğrulama örnekleri", "Ortak doğrulama örnekleri")):
        ax.set(title=title, xlabel="Epoch", ylabel="Ağırlıklı Macro-F1", ylim=(0, 1))
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output/"validation_curves.png", dpi=170)
    plt.close(fig)
    old, new = evaluation["common_test"]["geometry_v2"], evaluation["common_test"]["pixel"]
    lines = [
        "MİMİK STUDIO / GÖRÜNTÜ MODELİ V3 — 30 KASIM 2026", "",
        "SONUÇ",
        "Seçilen model: %75 ResNet18 + %25 MobileNet V3 Small olasılık birleşimi.",
        "İki ağ, resmî torchvision ImageNet ağırlıklarından başlayarak RTX 4060 Laptop GPU üzerinde ince ayarlandı.",
        "Ağırlıklar, sıcaklıklar ve en iyi epoch yalnızca doğrulama verisiyle seçildi; test seçime katılmadı.",
        f"Tüm test: {metrics['samples']:,} görsel. Ağırlıklı doğruluk %{100*metrics['weighted_accuracy']:.2f}; ağırlıklı Macro-F1 {metrics['weighted_macro_f1']:.4f}.",
        f"Ham kayıt doğruluğu %{100*metrics['raw_accuracy']:.2f}; ham Macro-F1 {metrics['raw_macro_f1']:.4f}.",
        f"Aynı {new['samples']} eski test örneğinde: V2 Macro-F1 {old['weighted_macro_f1']:.4f} → V3 {new['weighted_macro_f1']:.4f}.",
        f"Aynı örneklerde ağırlıklı doğruluk: %{100*old['weighted_accuracy']:.2f} → %{100*new['weighted_accuracy']:.2f}.",
        "Ağırlıklar, aynı görsel ailesinden çoğaltılmış kayıtların etkisini azaltır. Bu metrikler oyunculuk puanı değildir.", "",
        "VERİ",
        "Toplam 74.694 kullanılabilir yüz görüntüsü: 55.539 eğitim, 9.049 doğrulama, 10.106 test.",
        "Yeni FER CSV ve telefon fotoğrafları, önceki altı kaynakla birlikte kullanıldı; HEIC görselleri de açıldı.",
        "48×48 FER görselleri, 478 nokta bulunamadığı için elenmedi; piksel modeli doğrudan bu görsellerden öğrenir.",
        "archive (23).zip içindeki 71.774 JPEG, FER CSV'nin türevleri ve kendi tekrarlarıydı; bağımsız yeni veri sayılmadı.",
        "archive (22).zip EEG/fizyolojik sinyal içerdiğinden kamera görüntü modeline alınmadı.",
        "Etiket çelişkisi, maske, mozaik, geçersiz kutu ve çözülmemiş döndürme sorunları raporlu olarak dışarıda tutuldu.",
        "Aynı bilinen görsel grubu bölümler arasında paylaşılmadı. Resmî FER holdoutları ve önceki içerik holdoutları korundu.",
        "Kişi/çoğaltma kökeni belirsiz telefon ve GFFD kaynakları yalnızca eğitimde kullanıldı.", "",
        "SINIF BAZINDA AĞIRLIKLI TEST F1 / HAM ÖRNEK SAYISI"]
    for title, values in zip(names, metrics["per_class"].values()):
        lines.append(f"{title}: F1 {values['f1']:.4f}; n={values['raw_support']}")
    lines += ["", "40 PROFİL VE KAMERA ARAYÜZÜ",
        "Model 8 temel görünür ifade üretir. E001–E040 kimlikli 40 ayrıntılı profil ayrıca korundu.",
        "16 hareket, 478 noktadan çıkarılan 11 nötr göreli geometrik ölçümle izlenir. Ölçek ve görüntü düzlemindeki baş eğimi normalize edilir.",
        "Her profil için hedef aralıkları, hareket ağırlıkları, kısa senaryo ve 4 aşamalı 10 saniyelik prova vardır.",
        "Gerekli hareketlerin varlığı, hedef aralığı ve zamansal hareket birlikte puanlanır; nötr yüz kızgınlık puanı kazanmaz.",
        "Tekrarlı ağız açma gereken egzersizlerde sabit bir duruş en fazla 65/100 alabilir. Koruma sayacı 70/100 ve üzerinde ilerler.",
        "CNN olasılıkları profil aday sıralamasına %10 destek verir; seçilen egzersizin puanı geometrik hareket tarifinden hesaplanır.",
        "40 senaryo kartında canlı uyum; Kurallar sekmesinde her hareketin ölçümü ve hedefi; Temel model sekmesinde 8 sınıf görünür.",
        "Kişisel referans oturum belleğinde tutulur. Yeni nötr kaydı, önceki nötr kayda göre alınmış referansları siler.",
        "Nokta görünümü: kapalı / 11 / konturlar / 478 / ağ. Noktaları gizlemek ölçülen 478 noktayı azaltmaz.",
        "Yüz kaybolunca eski puanlar temizlenir ve prova süresi duraklar. Görüntüler kaydedilmez; sayısal sonuçlar isteğe bağlı CSV'ye aktarılır.", "",
        "PRATİK SINIRLAR",
        "Bu çalışma, karşılaştırılan adaylar arasında doğrulamayla seçilen sürümdür; genel olarak en iyi model iddiası yoktur.",
        "Kaynak etiketleri uzmanlarca doğrulanmadı. Kişi bağımsız gerçek kamera başarısı henüz ölçülmedi.",
        "Ağlama toplam 98 görsel, eğitimde 73 ve testte yalnızca 12 görselle temsil ediliyor. Bu sınıfın sonucu belirsizdir.",
        "40 profilin eşikleri deneysel hareket tarifleridir; eğitmen onaylı duygu/oyunculuk sınıflandırması değildir.",
        "İki boyutlu geometri, özellikle derinlik, burun kırışması, örtülme ve kafa açısında kusursuz ölçüm sağlamaz.",
        "Acı/buruk tebessüm gibi örtüşen tarifler tek bir kesin etiket olarak zorlanmaz; yakın adaylar gösterilir.",
        "Arşiv sağlayıcılarının lisans beyanları ticari kullanım için tüm hakların doğrulandığı anlamına gelmez.", "",
        "DOĞRULAMA VE DOSYALAR",
        "integrity_verification.json: bütün piksel SHA-256'ları, bilinen grupların bölüm ayrımı, seçimin ve eski V1'in korunması.",
        "runtime_verification.json: TorchScript dışa aktarımının yeniden yüklenmesi ve eşdeğerliği.",
        "../studio/replay_smoke.json: bir eğitim fotoğrafıyla yazılım akış testi; tanıma başarısı testi değildir.",
        "../studio/camera_smoke.json: fiziksel kameranın 30 karelik bağlantı testi; bu denemede yüz tespit edilmedi.",
        "evaluation_report.json, validation_comparison.json, confusion_matrix.png ve validation_curves.png ayrıntıları içerir.",
        "Üretilen modeli yeniden eğitmeden Mimik_Studio_Baslat.cmd ile açın.",
        "Eğitim scripts: unpack_pixel_v3.py → prepare_pixel_v3.py → train_pixel_v3.py. Dondurulmuş seçim üstüne eğitim engellenir.",
        "Ham veri ve sanal ortam dağıtım paketine dahil edilmez. Eski V1/V2 dosyaları korunur."]
    (output/"egitim_sonucu.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"report": str(output/"egitim_sonucu.txt"), "plots": 2, "macro_f1": metrics["weighted_macro_f1"]}))


if __name__ == "__main__":
    main()
