# Model kartı — deneysel karışım

- Sürüm hazırlığı: 2026-12-04. Ağırlık ve ölçüm kaynağı: mevcut dondurulmuş V3/GitHub entegrasyonu.
- Yerel görüntü modeli: %75 ResNet18 + %25 MobileNet V3 Small olasılık birleşimi.
- Aktif entegrasyon: %75 yerel model + %25 EmotiEffLib B2. Harici modelde ağlama sınıfı yoktur; bu olasılık yerel modelden korunur.
- Temel sınıflar: nötr, gülümseme, üzgün ifade, ağlama ifadesi, kızgınlık, korku, tiksinme, şaşkınlık.
- Kırk ince profil: öğrenilmiş 40 sınıflı model değil; deneysel geometrik hareket tarifleri.

## Veriler ve ölçüm

74.694 kullanılabilir kayıt ayrıldı: 55.539 eğitim / 9.049 doğrulama / 10.106 test. Bilinen görsel aileleri ayrıldı; güvenilir katılımcı kimlikleri bulunmadığından kişi bağımsızlık kanıtlanmadı. Kaynak etiketleri bütünüyle uzman denetiminden geçmedi.

Tam testte ham doğruluk %70.58, ağırlıklı doğruluk %71.68, ağırlıklı Macro-F1 0.6701. Ağırlıklar görsel ailelerinden çoğaltılmış örneklerin etkisini azaltır. Ağırlıklı doğruluk, her 100 kullanıcıda kaç doğru sonuç alınacağının doğrudan ölçümü değildir.

Gözlenen test yüzdeleri özgün fotoğraf koleksiyonuna aittir. Hazır ağların önceki eğitim fotoğraflarıyla örtüşme dışlanamadı. Ağlama için yalnızca 12 test örneği vardır. Farklı kişiler, telefonlar, ışık ve açılarda performans belirsizdir. Mobil başarı, eğitmen yararlılığı ve 40 profilin eşikleri ayrıca doğrulanmalıdır.

## Amaçlanan kullanım

Kişinin kendi isteğiyle yaptığı mimik provasında hareket farklarını görmek ve senaryo çalışmak. Yüzdeki görünür hareketlerden gerçek içsel duygu, ruh sağlığı, karakter veya oyunculuk değeri çıkarmak için kullanılmaz.

## Dürüst ürün açıklaması

Önerilen ifade: **“Yüz hareketlerini izleyen, senaryolu mimik provası için deneysel yardımcı.”**

Kaçınılacak iddialar: “Duyguları herkeste %71,68 doğru ölçer”, “oyunculuk yeteneğini objektif puanlar”, “eğitmenin yerine geçer”, “telefonda doğrulanmış başarı”. Bu iddialar mevcut deneylerle desteklenmiyor.

Ücretli mobil sürüme hazır olunduğu bu fotoğraf testiyle gösterilmedi. Önce gönüllü kullanıcılar ve oyunculuk eğitmenleriyle gerçek cihaz pilotu yapılmalı; özellikle yanlış/yararsız öneriler, başarısız ölçümler ve zayıf sınıflar kaydedilmelidir. Belirlenen hedef oranlar elde edilmiş sonuç veya evrensel standart gibi sunulmamalıdır.
