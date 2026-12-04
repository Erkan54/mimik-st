"""Generate a source-linked report from the completed GitHub integration run."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from basic_v2_common import save_json,sha

ROOT=Path(__file__).resolve().parent


def read(name):return json.loads((ROOT/name).read_text(encoding="utf-8-sig"))


def main():
    inventory=read("reports/github_integrations/research_inventory.json")
    evaluation=read("reports/github_integrations/evaluation_report.json")
    quality=read("reports/github_integrations/data_quality_report.json")
    verification=read("reports/github_integrations/studio_integration_verification.json")
    selection=read("models/github/selection.json")["selected"]
    roles={
        "serengil/deepface":("Kuruldu ve kullanıldı","0.0.105 / ONNX ifade API'si sınandı, GPU karşılaştırması ve kamera seçeneği eklendi."),
        "sb-ai-lab/EmotiEffLib":("Kuruldu ve kullanıldı","1.1.1 / B0 ve B2 ONNX modelleri karşılaştırıldı; B2 seçilen birleşime katıldı."),
        "cosanlab/py-feat":("Kuruldu ve kullanıldı","2.1.5 / 20 AU için bağımsız referans fotoğrafı analizi; kimlik ve bakış modelleri kapalı."),
        "cleanlab/cleanlab":("Kuruldu ve kullanıldı","2.9.0 / ayrılmış doğrulama verisinde 1.832 insan inceleme adayı üretildi."),
        "microsoft/FERPlus":("İndirildi ve kullanıldı","35.887 satırlık oylar özgün FER satır sırasıyla eşlendi; eğitim etiketi önerileri üretildi."),
        "TadasBaltrusaitis/OpenFace":("İncelendi","C++ AU/poz aracı. Bu sürümde AU desteği Py-Feat ile sağlandı; ikinci AU motoru eklenmedi. Ticari lisansı ayrı."),
        "Talented-Q/POSTER_V2":("İncelendi","43,7M parametreli araştırma modeli; birden çok ön eğitim ve Drive/Baidu ağırlık bileşeni istiyor. Bu aşamada hafif modeller karşılaştırıldı."),
        "zczcwh/POSTER":("İncelendi","Önceki POSTER mimarisi; yeni kamera sürümüne eklenmedi."),
        "justinshenk/fer":("İncelendi","Ek TensorFlow/facenet-pytorch bağımlılıkları istiyor. İkinci eski FER tabanlı motor yerine DeepFace ONNX karşılaştırması kullanıldı."),
    }
    lines=["GITHUB ARAŞTIRMASI VE MİMİK STUDIO ENTEGRASYONU — 30 KASIM 2026","",
           "KAPSAM","Yüz ifadeleri ve yüz hareketleriyle ilgili popüler projeler incelendi. Metin duygu analizi bu kamera uygulamasının kapsamına alınmadı.",
           "Depo bilgileri, yıldız sayıları, commit kimlikleri, kaynak/lisans dosyaları ve model SHA-256 kayıtları saklandı.",
           "Tüm kütüphane özellikleri yerine uygulamayla ilgili ifade, veri inceleme ve AU işlevleri çalıştırıldı.","",
           "DEPOLAR / YILDIZ SAYILARI / KULLANIM"]
    for repo in sorted(inventory["repositories"],key=lambda item:-item.get("stars",0)):
        name=repo["repository"]
        if "error" in repo:
            lines.append(f"{name}: erişim sonucu {repo['error']}; doğrulanmış bir kurulum adayı sayılmadı.")
            continue
        state,role=roles[name]
        lines += [f"{name} — {repo['stars']:,} yıldız — {state}",f"  {repo['url']}",f"  {role}",
                  f"  Sabit kaynak commit: {repo['commit']}; API lisans kimliği: {repo['code_license']}."]
    lines += ["","KURULAN ORTAMLAR",
              ".venv-pixels: mevcut kamera ortamına ONNX Runtime GPU 1.23.2 eklendi. Mevcut PyTorch CUDA 2.7.1 ve MediaPipe ortamı korundu.",
              ".venv-github: DeepFace, EmotiEffLib ve Cleanlab için ayrı Python 3.10 ortamı.",
              ".venv-github-au: Py-Feat 2.1.5 için Python 3.13.13, CPU PyTorch 2.15.0, torchvision 0.29.2 ve TorchCodec 0.17.0.",
              "TorchCodec/PyTorch ABI uyumsuzluğu bu ayrı ortamda güncel uyumlu CPU sürümleriyle giderildi. Kamera GPU ortamı yükseltilmedi.",
              "Tam sürümler requirements-studio.lock.txt, requirements-github-tools.lock.txt ve requirements-github-au.lock.txt dosyalarındadır.","",
              "KARŞILAŞTIRMA VE SEÇİM",
              "Aynı sabit gri 128×128 yüz kırpımları, her modelin kendi giriş boyutu ve normalizasyonuyla işlendi.",
              "EmotiEffLib B0/B2 ve DeepFace, yerel V3 ile aynı 9.049 doğrulama ve 10.106 test kaydında karşılaştırıldı.",
              "Aday birleşimler yalnızca doğrulamada seçildi; seçim JSON'u test çalıştırılmadan önce sabitlendi.",
              "Seçim ölçütü: %70 tam doğrulama + %30 ortak 967 doğrulama kaydının ağırlıklı Macro-F1 ortalaması.",
              f"Seçilen birleşim: %{selection['local_weight']*100:.0f} yerel V3 + %{(1-selection['local_weight'])*100:.0f} EmotiEffLib B2.",
              "Hazır modeller ağlama sınıfı üretmez. Yedi ortak sınıf eşlenir; ağlama olasılığı daima yerel CNN'den korunur.",
              "B0 modelindeki contempt/küçümseme ağlama olarak eşlenmez; kapsam dışı sınıf çıkarılıp kalanlar normalize edilir.","",
              "TAM TEST — AĞIRLIKLI DOĞRULUK / HAM DOĞRULUK / AĞIRLIKLI MACRO-F1"]
    titles={"local_v3":"Yerel V3 (bu çalışmada yeniden ölçülen)","emotieff_b0":"B0 + yerel ağlama", "emotieff_b2":"B2 + yerel ağlama",
            "deepface":"DeepFace + yerel ağlama","selected_blend":"Seçilen birleşim"}
    for name,metrics in evaluation["models"].items():
        lines.append(f"{titles[name]}: %{100*metrics['weighted_accuracy']:.2f} / %{100*metrics['raw_accuracy']:.2f} / {metrics['weighted_macro_f1']:.4f}")
    before=evaluation["common_test"]["local_v3"]
    after=evaluation["common_test"]["selected_blend"]
    lines += ["",f"Aynı 1.001 eski test örneğinde ağırlıklı doğruluk: %{100*before['weighted_accuracy']:.2f} → %{100*after['weighted_accuracy']:.2f}.",
              f"Aynı örneklerde Macro-F1: {before['weighted_macro_f1']:.4f} → {after['weighted_macro_f1']:.4f}.",
              "Buradaki yerel V3 baz çizgisi aynı çalışma zamanında yeniden hesaplandı. İlk eğitimdeki karma hassasiyetli değerlendirmeden küçük farklar görülebilir.","",
              "ÖLÇÜMÜN SINIRLARI",
              "Harici modeller önceden AffectNet, FER veya web kaynaklı yüz görselleriyle eğitilmiştir. Bizim web kaynaklarıyla örtüşme tamamen dışlanamadı.",
              "Bu nedenle yüzdeler mevcut fotoğraf koleksiyonundaki gözlenen sonuçlardır; tamamen bağımsız, yeni kişilerde canlı kamera başarısının kanıtı değildir.",
              "Veriler ve etiketler farklı olduğu için GitHub README'lerindeki RAF-DB/AffectNet yüzdeleri kendi testimizin doğruluğu gibi aktarılmadı.",
              "Kırk ayrıntılı oyunculuk profili, mevcut deneysel hareket tarifleri olarak korunur. Bu entegrasyon onları etiketlenmiş 40 sınıflı modele dönüştürmez.","",
              "FER+ VE CLEANLAB'İN FİİLÎ KULLANIMI",
              f"FER+ oyları: {quality['ferplus_annotations']:,} satır. Yerel eğitimle eşleşen {quality['ferplus_counts']['training_matched']:,} kayıt.",
              f"En az %60 oyla kapsam içi öneri: {quality['ferplus_counts']['training_confident_in_scope']:,}; mevcut etiketten farklı: {quality['ferplus_counts']['training_confident_disagreement']:,}.",
              "Önemli eşleme ayrıntısı: FER+ dosya adı sayacı yüz olmayan satırları atlar. Eşleme özgün CSV satır sırası ve Usage alanıyla yapıldı.",
              "Öneriler data/ferplus_overlay/training_label_suggestions.csv içinde saklanır. Test/doğrulama anotasyonları ayrı ve yalnızca referans amaçlıdır.",
              f"Cleanlab, {quality['cleanlab']['validation_samples']:,} ayrılmış doğrulama tahmininde {quality['cleanlab']['review_candidates']:,} inceleme adayı çıkardı.",
              "Aday işaretleri hata kanıtı değildir. Otomatik yeniden etiketleme yapılmadı ve sabit test etiketleri değiştirilmedi.",
              "Bu araçlar yeni bağımsız ağlama fotoğrafları sağlamaz; ağlama örneği eksikliği sürer.","",
              "ARAYÜZDE KULLANIM",
              "Ayarlar > Kamera ve model: önerilen birleşim, yerel V3, EmotiEffLib B0/B2, DeepFace ve geometrik V2 arasında seçim.",
              "Ayarlar > Model karşılaştırması: aynı çalışmadaki doğrulama/test F1 tablosu.",
              "Referans AU sekmesi: tek yüz içeren fotoğraf seç; Py-Feat 20 AU varlık olasılığını ayrı işlemde çıkarır.",
              "Bu AU değerleri doğrudan FACS şiddeti veya oyunculuk notu değildir. Canlı egzersiz puanı ayrı kalır.",
              "Kimlik, yaş, cinsiyet ve etnik köken çıkarımı açılmadı. Fotoğraf herhangi bir analiz servisine yüklenmez.",
              "Kamera kaydı yoktur. Referans fotoğrafı kopyalanmadan okunur; dosya kimliği ve sayısal AU sonucu yerelde saklanır.",
              "Py-Feat ilk kurulumda/ilk analizde herkese açık model ağırlıklarını indirir. Görüntü işleme yerelde yapılır.","",
              "DOĞRULAMA",
              "Upstream API kontrolü: hem EmotiEffLib recognizer hem DeepFace emotion-only API gerçekten çağrıldı; üretim ONNX uyarlamasıyla sonuçlar karşılaştırıldı.",
              "studio_integration_verification.json: seçilen birleşimin 12 doğrulama örneğinde çalışma zamanı eşdeğerliği ve gerçek Qt AU yardımcı işlemi.",
              f"Model çağrısı medyan {verification['median_model_ms']} ms; p95 {verification['p95_model_ms']} ms. Bu süre kamera/yüz takibi/arayüzü kapsamaz.",
              "reports/studio/replay_smoke.json: aynı hazır eğitim fotoğrafıyla kamera işleme, nötr kalibrasyon, 40 tarif ve tam prova akışı.",
              "Bu akış testi, gerçek bir kişinin canlı ifadeleri için doğruluk ölçümü değildir.","",
              "LİSANS VE KAYNAK KAYDI",
              "Kod, model ağırlığı ve eğitim verisi koşulları ayrı kaydedilir. Kodun MIT/Apache lisansı tüm ağırlıkların ticari haklarının doğrulandığı anlamına gelmez.",
              "OpenFace ticari lisansı ayrıdır. Py-Feat, checkpoint ve veri sağlayıcılarına göre farklı koşullar bildirir; ilgili LICENSES belgeleri kaynak anlık görüntülerindedir.",
              "Bu yerel araştırma entegrasyonu, bütün bileşenler için ticari dağıtım onayı olarak sunulmaz. Kaynak lisans metinleri pakette korunur.","",
              "ANA DOSYALAR",
              "models/github/runtime.json, registry.json, selection.json, benchmark_plan.json",
              "reports/github_integrations/evaluation_report.json, validation_comparison.json, data_quality_report.json",
              "third_party/github/sources/: sabit commit kaynak ve lisans dosyaları",
              "GitHub_Araclarini_Kur.cmd: ayrı araç ortamlarını kurar. Mimik_Studio_Baslat.cmd: uygulamayı açar."]
    destination=ROOT/"reports/github_integrations/GITHUB_ARACLARI_RAPORU.txt"
    destination.write_text("\n".join(lines)+"\n",encoding="utf-8")
    names=list(evaluation["models"])
    fig,ax=plt.subplots(figsize=(10,4.5))
    ax.bar([titles[n] for n in names],[evaluation["models"][n]["weighted_macro_f1"] for n in names],color=["#607d8b"]*4+["#159c82"])
    ax.set(ylim=(0,1),ylabel="Ağırlıklı Macro-F1",title="Aynı 10.106 test kaydında sabit modeller\nSeçim doğrulama verisiyle yapıldı; harici ön eğitim örtüşmesi dışlanamadı")
    plt.setp(ax.get_xticklabels(),rotation=18,ha="right",fontsize=9)
    fig.tight_layout();fig.savefig(ROOT/"reports/github_integrations/model_comparison.png",dpi=160);plt.close(fig)
    save_json(ROOT/"reports/github_integrations/integration_status.json",{"installed_and_used":["EmotiEffLib 1.1.1","DeepFace 0.0.105","Cleanlab 2.9.0","Py-Feat 2.1.5","FER+ annotations"],
              "selected_runtime":"models/github/runtime.json","detailed_report":str(destination.relative_to(ROOT)).replace("\\","/"),
              "selection_sha256":sha(ROOT/"models/github/selection.json"),"test_used_for_selection":False,
              "unknown_external_training_overlap":True,"frozen_local_v3_preserved":True})
    print(json.dumps({"report":str(destination),"selected_accuracy":evaluation["models"]["selected_blend"]["weighted_accuracy"]}))


if __name__=="__main__":main()
