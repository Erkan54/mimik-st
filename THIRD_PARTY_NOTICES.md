# Üçüncü taraf kaynaklar

Bu proje aşağıdaki araçları kullanır veya bunlarla birlikte çalışır:

- [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib): Apache-2.0 uygulama kodu; B2 ifade modeli ve resmi ONNX ön işleme sözleşmesi.
- [DeepFace](https://github.com/serengil/deepface): MIT uygulama kodu; isteğe bağlı ifade modeli.
- [Py-Feat](https://github.com/cosanlab/py-feat): MIT uygulama kodu; modele/veriye göre ayrı koşullar. Yalnızca referans AU aracı kullanılır.
- [Cleanlab](https://github.com/cleanlab/cleanlab): Apache-2.0; etiket inceleme adayları.
- [FER+](https://github.com/microsoft/FERPlus): Microsoft'un yayımladığı etiket oyları. Fotoğraflar yeni veri olarak sayılmaz.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe), [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [PySide6](https://doc.qt.io/qtforpython-6/licenses.html): kendi lisans ve dağıtım koşullarına tabidir.

Kod lisansı; model ağırlığı, eğitim verisi ve fotoğraf kullanım haklarıyla aynı şey değildir. Bu kaynak depo bütün bileşenler için ticari dağıtım izni iddiasında bulunmaz. Yüz fotoğrafları ve eğitilmiş model ikilileri kaynak depoya dahil edilmez. Ürünleştirmede her kullanılan checkpoint'in koşulları ayrıca değerlendirilmelidir.
