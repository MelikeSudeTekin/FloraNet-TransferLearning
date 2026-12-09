# Transfer Learning ile Bitki Hastalıkları Görüntü Sınıflandırma

Bu proje, **PlantVillage** veri setinin Patates (`Potato`) alt kümesi üzerinde **MobileNetV2** tabanlı iki aşamalı Transfer Learning (Feature Extraction + Fine-Tuning) uygulayarak yaprak hastalıklarını sınıflandırır.

## Sınıflar
1. `Potato___Early_blight` (Etiket: `0` — Erken Yanıklık)
2. `Potato___Late_blight` (Etiket: `1` — Geç Yanıklık)
3. `Potato___healthy` (Etiket: `2` — Sağlıklı)

## Proje Yapısı
- `train_and_evaluate.py`: Veri yükleme, ön işleme, iki aşamalı model eğitimi, test değerlendirmesi ve görselleştirme scripti.
- `outputs/`: Eğitim grafikleri, karmaşıklık matrisi ve örnek tahmin görsellerinin kaydedildiği klasör.
- `README.md`: Proje dokümantasyonu.

## Model Mimarisi ve Eğitim Akışı
- **Veri Bölme**: `seed=42` ile deterministik (stratified) **%70 Eğitim / %15 Doğrulama / %15 Test**, `224x224` boyutlandırma, `batch_size=32`, `tf.data.AUTOTUNE`.
- **Model İçi Ön İşleme ve Veri Artırma**:
  - `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.2)`, `RandomZoom(0.15)`
  - `tf.keras.applications.mobilenet_v2.preprocess_input`
- **Omurga ve Başlık**: `MobileNetV2(weights='imagenet', include_top=False)` + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(3, activation='softmax')`
- **Aşama 1 (Feature Extraction)**: Temel model dondurulmuş (`trainable=False`), `Adam(1e-3)`, `SparseCategoricalCrossentropy`, `10 epoch`, `EarlyStopping` & `ReduceLROnPlateau`.
- **Aşama 2 (Fine-Tuning)**: Son 25 katman eğitime açılır (`trainable=True`), `Adam(1e-5)` ile `5 epoch` ince ayar eğitimi yapılır.

## Kurulum ve Çalıştırma
```bash
pip install tensorflow tensorflow-datasets numpy matplotlib seaborn scikit-learn pillow
python train_and_evaluate.py
```

## Üretilen Çıktılar (`outputs/`)
- `training_history.png`: Eğitim ve doğrulama Accuracy / Loss grafikleri (Fine-Tuning başlangıcı işaretli).
- `confusion_matrix.png`: Test seti karmaşıklık matrisi ve sınıflandırma raporu (Precision, Recall, F1-Score).
- `correct_predictions.png`: Test setinden rastgele doğru tahmin örnekleri.
- `wrong_predictions.png`: Yanlış tahmin yapılan örnekler.
- `low_confidence_predictions.png`: Hata sayısı 5'ten az olduğunda en düşük güven skorlu tahminler.

