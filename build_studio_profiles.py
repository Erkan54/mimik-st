"""Compile 40 explicit, editable acting exercises from the planned catalog."""
import json
from pathlib import Path
from basic_v2_common import save_json

# Each target is lower bound, upper bound, relative weight. These are provisional
# movement recipes for coaching, not validated emotion-reading thresholds.
SPECS = [
 {"G01":[0,.12,1],"G02":[0,.12,1],"G03":[0,.12,1],"G07":[0,.12,1],"G08":[0,.12,1],"G12":[0,.12,1]},
 {"G07":[.18,.45,2],"G10":[.08,.4,.7],"G12":[0,.25,.7]},
 {"G07":[.55,1,2],"G10":[.25,.85,1],"G15":[.15,.75,.7]},
 {"G07":[.45,1,2],"G02":[.25,.8,1],"G05":[.18,.7,1],"G12":[.15,.6,.7]},
 {"G07":[.55,1,2],"G12":[.35,1,1.3],"G04":[.15,.65,.7]},
 {"G07":[.18,.55,1.5],"G09":[.2,.7,1.2],"G12":[0,.2,1]},
 {"G02":[.2,.65,1.5],"G08":[.2,.65,1.5],"G07":[0,.15,.6]},
 {"G02":[.25,.65,1.2],"G03":[.15,.55,1],"G09":[.2,.6,1],"G08":[.15,.55,1]},
 {"G08":[.2,.6,1.5],"G02":[.1,.45,.8],"G12":[.05,.35,.7],"G07":[0,.12,.6]},
 {"G02":[.2,.6,1.3],"G03":[.15,.6,1],"G09":[.3,.8,1.5],"G12":[0,.2,.8]},
 {"G02":[.3,.8,1.5],"G03":[.15,.6,1],"G08":[.2,.75,1.2],"G04":[.12,.6,.8]},
 {"G02":[.25,.75,1.3],"G03":[.2,.65,1],"G09":[.35,.85,1.5],"G11":[.12,.6,.7],"G12":[0,.25,.7]},
 {"G02":[.35,.85,1.5],"G03":[.2,.7,1],"G08":[.3,.8,1.4],"G04":[.2,.7,.8],"G12":[0,.3,.6]},
 {"G02":[.35,.9,1.2],"G03":[.25,.8,1],"G12":[.3,.9,1.4],"G10":[.15,.65,.7]},
 {"G01":[.12,.4,1],"G03":[.15,.45,1],"G09":[.15,.5,1],"G07":[0,.2,.6]},
 {"G01":[.25,.6,1.6],"G03":[.2,.65,1.5],"G04":[.12,.5,.8],"G09":[.15,.6,.7]},
 {"G01":[.35,.8,1.5],"G03":[.3,.85,1.4],"G09":[.4,.9,1.5],"G12":[0,.2,.8]},
 {"G01":[.55,1,1.5],"G03":[.45,1,1.5],"G04":[.25,.8,1],"G09":[.2,.9,.7]},
 {"G01":[.45,1,1.5],"G03":[.4,1,1.3],"G12":[.4,1,1.5],"G10":[.2,.8,.7]},
 {"G02":[.15,.5,1],"G03":[.1,.5,1],"G05":[.15,.5,1.2],"G09":[.15,.6,.8]},
 {"G02":[.25,.7,1.4],"G03":[.2,.6,1.2],"G10":[.15,.6,1],"G05":[.15,.65,1]},
 {"G02":[.3,.85,1],"G03":[.15,.65,.8],"G05":[.4,1,1.5],"G10":[.25,.8,1.3],"G12":[.15,.65,.8]},
 {"G02":[.5,1,1],"G05":[.65,1,1.5],"G10":[.4,1,1.3],"G12":[.35,.9,1]},
 {"G02":[.15,.5,1.3],"G05":[.15,.5,1.3],"G12":[.1,.4,1]},
 {"G02":[.45,1,1.3],"G05":[.4,1,1.3],"G12":[.4,1,1.5]},
 {"G02":[.35,.85,1.3],"G05":[.35,.9,1.3],"G12":[.15,.6,1]},
 {"G09":[.15,.6,1],"G14":[.12,.5,1.1],"G13":[.1,.5,.35],"G07":[0,.2,.7]},
 {"G14":[.3,.85,1.8],"G13":[.25,.8,.5],"G04":[.2,.7,1],"G10":[.1,.5,.8]},
 {"G14":[.55,1,1.8],"G13":[.4,1,.5],"G04":[.35,.9,1],"G12":[.1,.6,.6]},
 {"G16":[.35,.9,1.8],"G07":[.12,.5,1],"G14":[.1,.5,.8],"G12":[0,.25,.7]},
 {"G07":[.4,.9,1.6],"G02":[.3,.8,1],"G05":[.25,.8,1],"G12":[.2,.65,1]},
 {"G02":[.3,.85,1],"G03":[.2,.6,.8],"G05":[.4,1,1.3],"G10":[.3,.8,1.3],"G12":[.3,.85,1]},
 {"G03":[.35,.9,1.5],"G01":[.15,.6,1],"G05":[.3,.85,1.2],"G12":[.25,.8,1.3]},
 {"G02":[.35,.9,1.3],"G03":[.15,.6,.7],"G05":[.25,.75,1],"G08":[.2,.7,1.2],"G12":[.15,.6,.7]},
 {"G07":[.3,.8,1.5],"G02":[.3,.85,1.3],"G03":[.2,.65,1.1],"G04":[.2,.75,1],"G12":[.12,.65,.6]},
 {"G07":[.25,.7,1.6],"G01":[.3,.8,1.4],"G03":[.25,.8,1.3],"G04":[.15,.6,.7]},
 {"G07":[.15,.5,1.5],"G02":[.25,.7,1.3],"G03":[.15,.6,1],"G09":[.15,.6,.8]},
 {"G07":[.15,.5,1.5],"G02":[.25,.7,1.3],"G03":[.15,.6,1],"G09":[.15,.6,.8]},
 {"G02":[.35,.85,1.3],"G03":[.25,.7,1.1],"G05":[.25,.8,1.3],"G12":[.2,.75,1.2],"G13":[.1,.6,.3]},
 {"G01":[.2,.65,1.2],"G03":[.35,.9,1.5],"G04":[.25,.8,1],"G09":[.2,.7,.9],"G12":[.2,.7,.8]}
]
SCENES = [
 ("Perde açılmadan", "Sahne henüz başlamadı. Bir sandalyede sakin biçimde bekliyorsun.", "Yüzünü dinlendir; kaşlarını ve dudaklarını serbest bırak."),
 ("Küçük sır", "Arkadaşın sana güzel bir sürprizin sırrını verdi. Kimseye belli etmemeye çalışıyorsun.", "Dudak köşelerinde küçük bir tebessüm oluştur."),
 ("Beklenen buluşma", "Uzun zamandır görmediğin bir dostun kapıdan giriyor.", "Tebessümü genişlet; yanaklarının da harekete katılmasına izin ver."),
 ("Rol senin", "Çok istediğin rol için seçildiğini az önce öğrendin.", "Gülümsemene kaş ve göz açılmasını ekle."),
 ("Komik an", "Provadaki arkadaşın repliği beklenmedik biçimde söyledi; sahnedeki komik anı oynuyorsun.", "Gülümsemeden ağız açılmasına geç; hareketi birkaç kez tekrarla."),
 ("Ciddi toplantı", "Ciddi kalman gereken bir toplantıda komik bir şey duydun.", "Gülümseme başlasın, sonra dudaklarını tutarak geri çek."),
 ("Boş koltuk", "Beraber izlemeyi planladığınız oyunda yanındaki koltuk boş kalıyor.", "Kaş içlerine hafif yükselme, ağız köşelerine aşağı yön ver."),
 ("Tutulmayan söz", "Bir arkadaşın senin için önemli olan sözünü yine tutmadı.", "Üzgün üst yüzü korurken dudaklarını hafifçe tut."),
 ("Son seçme", "İyi geçen seçmenin ardından rolün başka bir oyuncuya verildiğini duyuyorsun.", "Önce durakla; yüzündeki beklenti yavaşça çözülsün."),
 ("İyiyim demek", "Hayal kırıklığı yaşıyorsun ama konuşmayı sakince sürdürmen gerekiyor.", "Üzgün üst yüzü koru; ağız hareketini kontrollü tut."),
 ("Duygulu mektup", "Bir karakter, kendisine değer verildiğini anlatan eski bir mektubu okuyor.", "Kaş, göz ve ağız hareketlerini birlikte ağlamaklı bir biçime getir."),
 ("Veda peronu", "Bir süre ayrı kalacağın birine veda ederken gözyaşını tutmaya çalışan karakteri oynuyorsun.", "Ağlamaklı üst yüze kontrollü dudak sıkmayı ekle."),
 ("Yalnız kalınca", "Karakter kalabalıktan uzaklaşıyor ve sakladığı üzüntüyü yüzünde bırakıyor.", "İfadeyi sessiz ağlama referansı gibi koru; çeneyi abartma."),
 ("Toparlanmaya çalışmak", "Duygusal bir sahnede karakter konuşmaya yeniden başlamaya çalışıyor.", "Ağlama biçimine küçük, aralıklı ağız açılmaları ekle."),
 ("Sözün kesildi", "Bir fikrini anlatırken üçüncü kez sözün kesiliyor.", "Hafif kaş çatma ve dudak tutmayla rahatsızlığı göster."),
 ("Sıradaki haksızlık", "Sıra sana gelmişken biri önüne geçiyor.", "Kaşlarının iç kısmını indirip birbirine yaklaştır."),
 ("Sakinim", "Toplantıda haksız bir eleştiri duydun. Cevabını kontrollü vermek istiyorsun.", "Üst yüzdeki gerilimi koru; dudaklarını tut, ağzını açma."),
 ("Sınır aşıldı", "Karakterin emeği, gözünün önünde küçümseniyor.", "Çatmayı belirginleştir; göz ve ağız gerilimini birlikte kullan."),
 ("Artık yeter", "Karakter uzun süredir söylemediği itirazını sonunda dile getiriyor.", "Kızgın üst yüzden belirgin ağız açılmasına geç; ses gerekmez."),
 ("Kapıdaki ses", "Bilmediğin bir odada kapının dışından bir ses geliyor.", "Gözlerini hafif aç; dudaklarını kontrollü tut."),
 ("Geciken mesaj", "Önemli bir haber bekliyorsun ve mesaj bir türlü gelmiyor.", "Kaş içlerini hafif yükseltip yaklaştır; ağızda gerilim oluştur."),
 ("Beklenmeyen karşılaşma", "Kurgu sahnesinde karakter, kaçındığı biriyle aniden karşılaşıyor.", "Göz açılmasına yatay ağız gerilmesini ekle."),
 ("Geri çekilme", "Karakter, sahnede beklemediği bir tehlikeyi fark etmiş gibi geri çekiliyor.", "Korku görünümünü belirginleştir; başını kameraya dönük tut."),
 ("Adını duydun", "Kalabalıkta biri adını beklenmedik bir anda söylüyor.", "Küçük bir kaş, göz ve çene açılması yap."),
 ("İmkânsız haber", "Karakter, doğru olmasına inanamadığı bir haber alıyor.", "Kaşlarını, gözlerini ve ağzını birlikte daha belirgin aç."),
 ("Zaman durdu", "Beklenmedik haberi duyunca birkaç saniye ne diyeceğini bilemiyorsun.", "Şaşkınlığa geç ve yüz hareketini sabit tut."),
 ("Beklediğin gibi değil", "Özenle beklediğin bir şey özensizce sunuluyor.", "Üst dudakta hafif hareket ve dudak tutma kullan."),
 ("Ekşi tat", "Hiçbir şey yemeden, beklenmedik ekşi bir tadı alan karakteri canlandır.", "Üst dudak ve burun çevresindeki hareketi göz kısılmasıyla birleştir."),
 ("Kötü koku", "Kurgu sahnesinde karakter hoşlanmadığı bir kokuyu fark ediyor.", "Tiksinme biçimini artır; tek başına ağzı açmakla yetinme."),
 ("Gösterişli iddia", "Bir karakter, inandırıcı bulmadığı büyük bir iddiayı dinliyor.", "Ağızda kontrollü, tek taraflı bir hareket dene."),
 ("Sürpriz kutlama", "Kapıyı açınca arkadaşlarının senin için kutlama hazırladığını görüyorsun.", "Şaşkınlık açılmasına gülümsemeyi ekle."),
 ("Beklenmeyen gürültü", "Sahnede beklenmedik bir ses duyulmuş gibi tepki veriyorsun.", "Şaşkın göz ve çeneye yatay ağız gerilmesini ekle."),
 ("Şaşırtan haksızlık", "Karakter, hem şaşırtan hem kızdıran bir karar duyuyor.", "Göz ve çene açılsın; kaşların yakınlaşmasını koru."),
 ("Son anda iptal", "Çok beklediğin buluşmanın son anda iptal olduğunu öğreniyorsun.", "Şaşkınlıktan üzgün kaş ve ağız biçimine geç."),
 ("Güzel bir veda", "Karakter, duygulandıran ama mutlu eden bir vedayı oynuyor.", "Gülümseyen ağızla ağlamaklı üst yüzü bir araya getir."),
 ("Nazik cevap", "Karakter kızgın olduğu birine nazikçe gülümseyerek karşılık veriyor.", "Ağız köşelerini kaldırırken kaş çatmayı koru."),
 ("İyiymiş gibi", "Karakter, canını sıkan bir habere küçük bir tebessümle karşılık veriyor.", "Küçük gülümsemeyi üzgün üst yüzle birleştir; kendi referansını alabilirsin."),
 ("Eski fotoğraf", "Karakter güzel ama geride kalmış bir anının fotoğrafına bakıyor.", "Hafif gülümseme ve üzgün üst yüzü birlikte koru."),
 ("Duygulandıran sürpriz", "Karakter, beklemediği duygulu bir jest karşısında ne yapacağını bilemiyor.", "Ağlamaklı kaş biçimine göz ve ağız açılmasını ekle."),
 ("Hem kırgın hem öfkeli", "Karakter, kırıldığı birine itiraz ederken duygulanıyor.", "Kaş yakınlaşması ve göz gerilimini ağlama biçimiyle birleştir.")
]


def main():
    root = Path(__file__).resolve().parent
    catalog = json.loads((root/"plans/expression_catalog_v1.json").read_text(encoding="utf-8"))
    assert len(SPECS) == len(SCENES) == len(catalog["profiles"]) == 40
    profiles = []
    for profile, targets, scene in zip(catalog["profiles"], SPECS, SCENES):
        targets = dict(targets)
        if 7 <= int(profile["id"][1:]) <= 30 and "smile" not in profile["parents"] and "G07" not in targets:
            targets["G07"] = [0., .16, 1.]
        assert set(targets) <= set(catalog["geometry_feature_families"])
        profiles.append({**profile, "targets": targets, "scenario": {"title": scene[0], "setup": scene[1], "direction": scene[2]},
                         "phases": [["Hazırlan", 2.], ["İfadeye geç", 3.], ["Koru", 3.], ["Gevşe", 2.]],
                         "status": "experimental_movement_recipe_not_expert_validated"})
    save_json(root/"rules/studio_profiles_v1.json", {"version": 1, "minimum_count": 30, "profiles": profiles,
              "semantics": "Acting target movement similarity; not verified internal emotion or overall acting quality."})
    print("40 scenario and movement recipes compiled")


if __name__ == "__main__":
    main()
