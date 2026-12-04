# Mimik Studio

Kameradaki yüz hareketlerini izleyerek **40 senaryolu mimik egzersizi** sunan deneysel masaüstü prototipi.

Bu sürüm **%75 yerel V3 + %25 EmotiEffLib B2** birleşimini kullanır. POSTER++ denemesi aktif sürümden çıkarıldı.

## Ölçülen sonuç

| Ölçüm | Sonuç |
|---|---:|
| Ayrılmış fotoğraf testi | 10,106 görsel |
| Ham doğru tahmin oranı | %70.58 |
| Görsel ailelerine göre ağırlıklı doğruluk | %71.68 |
| Ağırlıklı Macro-F1 | 0.6701 |

Seçim doğrulama verisiyle yapıldı. Bunlar **fotoğraf testi sonuçlarıdır**; yeni kişilerde canlı kamera veya mobil uygulama başarısı henüz ölçülmedi. Harici ön eğitim verileriyle olası örtüşme tamamen dışlanamadı. [Model kartı](MODEL_CARD.md) ve [test raporu](reports/github_integrations/evaluation_report.json) ölçümün kapsamını açıklar.

## Ne yapar?

- 8 temel ifade sınıfı için görüntü modeli olasılıkları gösterir.
- Nötr kalibrasyondan sonra kaş, göz ve ağız hareketlerini 40 deneysel hedef tarifiyle karşılaştırır.
- Hazırlan → ifadeye geç → koru → gevşe akışında senaryo provası yaptırır.
- Nokta yoğunluğu, kişisel hareket referansı, sayısal oturum sonuçları ve isteğe bağlı fotoğraf AU analizi sunar.

**0–100 egzersiz puanı, hareket tarifine uyumdur. Oyunculuğun veya kişinin içsel duygusunun doğruluk yüzdesi değildir.** Kırk profil henüz oyunculuk eğitmenleriyle doğrulanmadı. Ağlama sınıfının testte yalnızca 12 örneği vardır.

## Çalıştırma — Windows, Python 3.10 x64

Bu kaynak depo fotoğraf arşivlerini, kişisel ayarları, sanal ortamları veya model ikililerini içermez. Hazır ağırlıklar ayrı bir **runtime ZIP'inde** tutulur. Depoya yazma yetkisi bulunanlar paketi [Releases bölümündeki](https://github.com/Erkan54/mimik-st/releases) **v0.1.0-beta.1 taslağından** indirebilir. Model paketi herkese açık yayımlanmadı. Aşağıdaki adım için bu pakete veya kendi izinli yerel model paketine erişimin gerekir; yalnızca bu depoyu klonlamak kamera modelini çalıştırmaya yetmez. Kaynak/model/veri hakları ayrı değerlendirilmelidir.

1. `Mimik_Studio_Kur.cmd` ile kamera ortamını kur.
2. Yerel `Mimik_Studio_Runtime_v0.1.0-beta.1.zip` paketinden doğrulanmış ağırlıkları aktar:

   ```powershell
   .venv-pixels\Scripts\python.exe import_runtime_assets.py --from-local "D:\model-paketin\Mimik_Studio_Runtime_v0.1.0-beta.1.zip"
   ```

   `--from-local` özgün `Mimik_Studio_GitHub_Paketi.zip` dosyasını veya kaynak çalışma klasörünü de kabul eder. Dosyalar `runtime_assets.manifest.json` SHA-256 değerleriyle doğrulanır; mevcut farklı modellerin üstüne yazılmaz.
3. `Mimik_Studio_Baslat.cmd` dosyasını aç.
4. Kamerayı aç → yüzünü gevşetip üç saniyelik **Nötr ayarı** yap → senaryo seç → **Sahneyi başlat**.

Py-Feat ve veri inceleme araçları için isteğe bağlı `GitHub_Araclarini_Kur.cmd` kullanılır. AU ilk açılışta araç ağırlıklarını indirebilir; fotoğraf işleme yereldir.

## Doğrulama

Yerel ve bağımsız kaynak klasöründe **86 test çalıştırıldı: 85 geçti, TensorFlow ortamı isteyen 1 test atlandı**. Ayrı runtime ZIP'i sekiz dosyanın SHA-256 değerleriyle doğrulandı. Paket ve özgün çalışma klasörü aynı 12 doğrulama görselinde aynı olasılıkları üretti. [Paket çalışma raporu](reports/restore_mix_2026_12_04/source_runtime_smoke.json) tekli/toplu hesaplama farkını da kaydeder; bu kontrol yeni bir doğruluk veya canlı kamera testi değildir.

```powershell
.venv-pixels\Scripts\python.exe -m unittest discover -s tests -v
```

Veri bütünlüğü, eğitim ve kamera tekrar akışı komutları özgün yerel veri/model klasörlerini ister. Testlerdeki sentetik geçici girdiler gerçek eğitim verisi veya başarı kanıtı olarak kullanılmaz.

## Mobil ve ürün durumu

Bu depo bir Android/iOS uygulaması değildir. Telefon üzerinde gecikme, pil, ısınma, izin akışı ve model başarısı doğrulanmadı. Şu aşamada senaryolu mimik egzersizi için geliştirme/pilot sürümü olarak değerlendirilmelidir; kanıtlanmış duygu ölçeri veya eğitmen yerine geçen objektif oyunculuk notu olarak sunulmamalıdır.

Kamera görüntüsü varsayılan olarak kaydedilmez. Kullanıcının seçtiği referans fotoğrafından sayısal AU raporu yerelde oluşturulabilir. Kaynak/model/veri hakları için [üçüncü taraf notlarına](THIRD_PARTY_NOTICES.md) bak.
