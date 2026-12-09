"""
Transfer Learning ile Bitki Hastalıkları Görüntü Sınıflandırma
=============================================================
PlantVillage veri setinin Patates (Potato) alt kümesi üzerinde MobileNetV2
kullanarak iki aşamalı (Feature Extraction + Fine-Tuning) transfer öğrenme
eğitimi, değerlendirme ve görselleştirme scripti.
"""

from __future__ import annotations

import glob
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Sabitler ve Yapılandırma
# ---------------------------------------------------------------------------
SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

TARGET_CLASSES: List[str] = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

CLASS_DISPLAY_NAMES: Dict[int, str] = {
    0: "Early Blight\n(Erken Yanıklık)",
    1: "Late Blight\n(Geç Yanıklık)",
    2: "Healthy\n(Sağlıklı)",
}

CLASS_SHORT_NAMES: List[str] = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 5
FINE_TUNE_LAST_N_LAYERS = 25

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def set_reproducibility(seed: int = SEED) -> None:
    """Tüm rastgelelik kaynakları için deterministik seed ayarlar."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_prepare_data() -> (
    Tuple[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
    ]
):
    """
    TFDS üzerinden PlantVillage veri setini yükler, yalnızca 3 patates sınıfını
    filtreler, etiketleri 0-1-2 olarak yeniden eşler ve %70 Train / %15 Val / %15 Test
    olarak deterministik (stratified, seed=42) şekilde böler.
    """
    print("\n[1/5] PlantVillage veri seti TFDS üzerinden yükleniyor...")
    # TF 2.22 Windows üzerinde tf.io.gfile.glob köşeli parantezli glob kalıplarında
    # (ör. *.[jJ][pP][gG]) boş dönebildiğinden yalnızca yükleme sırasında fallback uygula.
    orig_gfile_glob = tf.io.gfile.glob

    def _win_safe_glob(pattern: str) -> List[str]:
        res = orig_gfile_glob(pattern)
        if not res and isinstance(pattern, (str, os.PathLike)):
            res = glob.glob(str(pattern))
        return res

    tf.io.gfile.glob = _win_safe_glob
    try:
        ds, info = tfds.load(
            "plant_village",
            split="train",
            with_info=True,
            as_supervised=True,
        )
    finally:
        tf.io.gfile.glob = orig_gfile_glob

    label_names: List[str] = info.features["label"].names
    orig_to_new_label: Dict[int, int] = {
        label_names.index(cls_name): new_idx
        for new_idx, cls_name in enumerate(TARGET_CLASSES)
    }
    target_orig_ids = set(orig_to_new_label.keys())

    print("Hedef sınıflar ve yeni etiket eşlemeleri:")
    for orig_id, new_id in orig_to_new_label.items():
        print(f"  - {label_names[orig_id]} (orijinal={orig_id}) -> {new_id}")

    images: List[np.ndarray] = []
    labels: List[int] = []

    # TensorFlow grafiği üzerinde yalnızca hedef sınıfları filtrele ve yeniden boyutlandır
    target_tensor = tf.constant(sorted(target_orig_ids), dtype=tf.int64)

    def _is_target(image: tf.Tensor, label: tf.Tensor) -> tf.Tensor:
        return tf.reduce_any(tf.equal(label, target_tensor))

    def _resize_img(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        image = tf.image.resize(image, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
        image = tf.cast(tf.clip_by_value(image, 0.0, 255.0), tf.uint8)
        return image, label

    filtered_ds = ds.filter(_is_target).map(_resize_img, num_parallel_calls=AUTOTUNE)

    for img_tensor, lbl_tensor in tfds.as_numpy(filtered_ds):
        images.append(img_tensor)
        labels.append(orig_to_new_label[int(lbl_tensor)])

    X = np.array(images, dtype=np.uint8)
    y = np.array(labels, dtype=np.int32)

    # %70 Train, %30 Temp -> Temp'i %50/%50 bölerek %15 Val, %15 Test elde et
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    print_dataset_summary(y_train, y_val, y_test)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def print_dataset_summary(
    y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray
) -> None:
    """Toplam ve sınıf bazlı Train / Val / Test veri sayılarını terminale yazdırır."""
    total = len(y_train) + len(y_val) + len(y_test)
    print("\n" + "=" * 65)
    print("VERİ SETİ DAĞILIM ÖZETİ (PlantVillage - Patates Alt Kümesi)")
    print("=" * 65)
    print(f"{'Sınıf':<26} {'Train':>8} {'Val':>8} {'Test':>8} {'Toplam':>8}")
    print("-" * 65)
    for cls_idx, cls_name in enumerate(CLASS_SHORT_NAMES):
        c_tr = int(np.sum(y_train == cls_idx))
        c_va = int(np.sum(y_val == cls_idx))
        c_te = int(np.sum(y_test == cls_idx))
        c_tot = c_tr + c_va + c_te
        print(f"{cls_name:<26} {c_tr:>8} {c_va:>8} {c_te:>8} {c_tot:>8}")
    print("-" * 65)
    print(
        f"{'TOPLAM':<26} {len(y_train):>8} {len(y_val):>8} {len(y_test):>8} {total:>8}"
    )
    print("=" * 65)


def make_tf_dataset(
    X: np.ndarray, y: np.ndarray, shuffle: bool = False
) -> tf.data.Dataset:
    """NumPy dizilerinden optimize edilmiş tf.data.Dataset oluşturur."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


def build_model() -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Data Augmentation, MobileNetV2 preprocess_input, dondurulmuş MobileNetV2
    tabanı ve sınıflandırma başlığını içeren modeli oluşturur.
    """
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
            tf.keras.layers.RandomRotation(0.2, seed=SEED),
            tf.keras.layers.RandomZoom(0.15, seed=SEED),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    x = tf.keras.layers.Rescaling(1.0, name="to_float")(inputs)
    x = data_augmentation(x)
    x = tf.keras.layers.Lambda(
        tf.keras.applications.mobilenet_v2.preprocess_input,
        output_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        name="mobilenetv2_preprocess",
    )(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        len(TARGET_CLASSES), activation="softmax", name="predictions"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PotatoDiseaseMobileNetV2")
    return model, base_model


def train_two_stages(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
) -> Tuple[Dict[str, List[float]], int]:
    """
    Aşama 1 (Feature Extraction) ve Aşama 2 (Fine-Tuning) eğitimlerini çalıştırır.
    Birleştirilmiş eğitim geçmişini ve fine-tuning başlangıç epoch indeksini döndürür.
    """
    # --- AŞAMA 1: Feature Extraction ---
    print("\n[2/5] Aşama 1: Feature Extraction eğitimi başlıyor...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks_stage1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history_s1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE1_EPOCHS,
        callbacks=callbacks_stage1,
        verbose=1,
    )

    fine_tune_start_epoch = len(history_s1.history["loss"])

    # --- AŞAMA 2: Fine-Tuning ---
    print(
        f"\n[3/5] Aşama 2: Fine-Tuning başlıyor "
        f"(son {FINE_TUNE_LAST_N_LAYERS} katman açılıyor, lr=1e-5)..."
    )
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_LAST_N_LAYERS]:
        layer.trainable = False

    trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"MobileNetV2 toplam katman: {len(base_model.layers)}, eğitilebilir: {trainable_count}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks_stage2 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history_s2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=STAGE2_EPOCHS,
        callbacks=callbacks_stage2,
        verbose=1,
    )

    combined_history: Dict[str, List[float]] = {
        key: history_s1.history[key] + history_s2.history[key]
        for key in ["accuracy", "val_accuracy", "loss", "val_loss"]
    }
    return combined_history, fine_tune_start_epoch


def plot_training_history(
    history: Dict[str, List[float]], fine_tune_start: int, save_path: Path
) -> None:
    """Eğitim/Doğrulama Accuracy ve Loss grafiklerini Fine-Tuning çizgisiyle kaydeder."""
    epochs = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=180)

    # Accuracy
    axes[0].plot(epochs, history["accuracy"], "o-", label="Train Accuracy", linewidth=2)
    axes[0].plot(epochs, history["val_accuracy"], "s-", label="Validation Accuracy", linewidth=2)
    axes[0].axvline(
        x=fine_tune_start + 0.5,
        color="crimson",
        linestyle="--",
        linewidth=1.6,
        label="Fine-Tuning Başlangıcı",
    )
    axes[0].set_title("Model Doğruluğu (Accuracy)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    # Loss
    axes[1].plot(epochs, history["loss"], "o-", label="Train Loss", linewidth=2)
    axes[1].plot(epochs, history["val_loss"], "s-", label="Validation Loss", linewidth=2)
    axes[1].axvline(
        x=fine_tune_start + 0.5,
        color="crimson",
        linestyle="--",
        linewidth=1.6,
        label="Fine-Tuning Başlangıcı",
    )
    axes[1].set_title("Model Kaybı (Loss)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.suptitle(
        "MobileNetV2 Transfer Learning - Eğitim ve Doğrulama Geçmişi",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_and_report(
    y_true: np.ndarray, y_pred: np.ndarray, save_path: Path
) -> np.ndarray:
    """Karmaşıklık matrisini ve sınıflandırma metriklerini görselleştirip kaydeder."""
    cm = confusion_matrix(y_true, y_pred)
    report_str = classification_report(
        y_true, y_pred, target_names=CLASS_SHORT_NAMES, digits=4
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 5.5), dpi=180, gridspec_kw={"width_ratios": [1.15, 1]}
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[CLASS_DISPLAY_NAMES[i] for i in range(3)],
        yticklabels=[CLASS_DISPLAY_NAMES[i] for i in range(3)],
        ax=axes[0],
        cbar=True,
        annot_kws={"size": 13, "weight": "bold"},
    )
    axes[0].set_title("Karmaşıklık Matrisi (Test Seti)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Tahmin Edilen Sınıf", fontsize=11)
    axes[0].set_ylabel("Gerçek Sınıf", fontsize=11)

    axes[1].axis("off")
    axes[1].set_title("Sınıflandırma Raporu (Test Seti)", fontsize=13, fontweight="bold")
    axes[1].text(
        0.02,
        0.55,
        report_str,
        fontfamily="monospace",
        fontsize=10.5,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f9fc", edgecolor="#cbd5e1"),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cm


def plot_prediction_grid(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    indices: np.ndarray,
    title: str,
    save_path: Path,
    empty_message: str | None = None,
) -> None:
    """Seçili örnek indeksleri için görselleri ve tahmin bilgilerini grid olarak kaydeder."""
    n = len(indices)
    if n == 0:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=180)
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            empty_message or "Gösterilecek örnek bulunamadı.",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
        )
        plt.title(title, fontsize=14, fontweight="bold")
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows), dpi=180)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= n:
            ax.axis("off")
            continue
        idx = int(indices[ax_idx])
        true_lbl = int(y_true[idx])
        pred_lbl = int(y_pred[idx])
        conf = float(probs[idx, pred_lbl]) * 100.0
        is_correct = true_lbl == pred_lbl
        color = "darkgreen" if is_correct else "crimson"

        ax.imshow(images[idx])
        ax.axis("off")
        ax.set_title(
            f"Gerçek: {CLASS_SHORT_NAMES[true_lbl]}\n"
            f"Tahmin: {CLASS_SHORT_NAMES[pred_lbl]} ({conf:.2f}%)",
            fontsize=10.5,
            fontweight="bold",
            color=color,
            pad=8,
        )

    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_most_confused_pairs(cm: np.ndarray) -> None:
    """Confusion matrix üzerinden en çok karıştırılan sınıf çiftlerini raporlar."""
    pairs: List[Tuple[int, str, str]] = []
    for i in range(len(CLASS_SHORT_NAMES)):
        for j in range(len(CLASS_SHORT_NAMES)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), CLASS_SHORT_NAMES[i], CLASS_SHORT_NAMES[j]))

    pairs.sort(reverse=True, key=lambda item: item[0])

    print("\nEN ÇOK KARIŞTIRILAN SINIF ÇİFTLERİ:")
    if not pairs:
        print("  - Model test setinde hiçbir sınıf çiftini karıştırmamıştır (0 hata).")
    else:
        for count, actual_cls, pred_cls in pairs:
            print(f"  - Gerçek: {actual_cls} -> Tahmin: {pred_cls} ({count} adet)")


def evaluate_and_export(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    X_test: np.ndarray,
    y_test: np.ndarray,
    history: Dict[str, List[float]],
    fine_tune_start: int,
) -> None:
    """Test değerlendirmesini yapar ve tüm görsel/metin çıktıları üretir."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[4/5] Test seti üzerinde değerlendirme yapılıyor...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    max_confs = np.max(probs, axis=1)

    print("\n" + "=" * 65)
    print("TEST SETİ DEĞERLENDİRME SONUÇLARI")
    print("=" * 65)
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f} (%{test_acc * 100:.2f})")
    print("-" * 65)
    print("Sınıflandırma Raporu:")
    print(classification_report(y_test, y_pred, target_names=CLASS_SHORT_NAMES, digits=4))

    # 1. Eğitim geçmişi grafiği
    plot_training_history(history, fine_tune_start, OUTPUT_DIR / "training_history.png")

    # 2. Confusion matrix ve sınıflandırma raporu
    cm = plot_confusion_matrix_and_report(
        y_test, y_pred, OUTPUT_DIR / "confusion_matrix.png"
    )
    print_most_confused_pairs(cm)
    print("=" * 65)

    # 3. Doğru tahmin örnekleri (rastgele en az 5, burada 6 örnek)
    rng = np.random.default_rng(SEED)
    correct_indices = np.where(y_pred == y_test)[0]
    n_correct_show = min(6, len(correct_indices))
    selected_correct = rng.choice(correct_indices, size=n_correct_show, replace=False)
    plot_prediction_grid(
        X_test,
        y_test,
        y_pred,
        probs,
        selected_correct,
        "Test Seti - Rastgele Doğru Tahmin Örnekleri",
        OUTPUT_DIR / "correct_predictions.png",
    )

    # 4. Yanlış tahmin örnekleri ve gerekirse düşük güven skorlu örnekler
    wrong_indices = np.where(y_pred != y_test)[0]
    if len(wrong_indices) > 0:
        # En yüksek hatalı güven skoruna göre veya tüm hatalardan en fazla 6 tane seç
        n_wrong_show = min(6, len(wrong_indices))
        selected_wrong = wrong_indices[:n_wrong_show]
        plot_prediction_grid(
            X_test,
            y_test,
            y_pred,
            probs,
            selected_wrong,
            f"Test Seti - Yanlış Tahmin Örnekleri (Toplam {len(wrong_indices)} Hata)",
            OUTPUT_DIR / "wrong_predictions.png",
        )
    else:
        plot_prediction_grid(
            X_test,
            y_test,
            y_pred,
            probs,
            np.array([], dtype=int),
            "Test Seti - Yanlış Tahmin Örnekleri",
            OUTPUT_DIR / "wrong_predictions.png",
            empty_message="Test setinde yanlış tahmin bulunamadı (%100 Doğruluk).",
        )

    if len(wrong_indices) < 5:
        low_conf_indices = np.argsort(max_confs)[:6]
        plot_prediction_grid(
            X_test,
            y_test,
            y_pred,
            probs,
            low_conf_indices,
            "Test Seti - En Düşük Güven Skorlu (En Kararsız) Tahminler",
            OUTPUT_DIR / "low_confidence_predictions.png",
        )

    print("\n[5/5] Tüm çıktılar başarıyla kaydedildi:")
    for file_path in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {file_path}")


def main() -> None:
    set_reproducibility(SEED)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_and_prepare_data()

    train_ds = make_tf_dataset(X_train, y_train, shuffle=True)
    val_ds = make_tf_dataset(X_val, y_val, shuffle=False)
    test_ds = make_tf_dataset(X_test, y_test, shuffle=False)

    model, base_model = build_model()
    model.summary()

    history, fine_tune_start = train_two_stages(model, base_model, train_ds, val_ds)
    evaluate_and_export(model, test_ds, X_test, y_test, history, fine_tune_start)


if __name__ == "__main__":
    main()

