import os
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
import shutil
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# =========================
# 1. CẤU HÌNH
# =========================
BASE_PATH = r"E:\ML\Final Dataset"
OUTPUT_DIR = r"E:\ML\Processed_Dataset"
IMG_SIZE = 224
MAX_SAMPLES_PER_DISEASE = 3000

data = []
labels = []
paths = []

print("Bắt đầu pipeline tiền xử lý dữ liệu...")
print("=" * 60)

# =========================
# 2. KHẢO SÁT DATASET
# =========================
plant_types = sorted([
    f for f in os.listdir(BASE_PATH)
    if os.path.isdir(os.path.join(BASE_PATH, f))
])

print(f"Tổng số loại cây: {len(plant_types)}")
print("Các loại cây:", plant_types)
# =========================
# 3. LOAD + PREPROCESS + LỌC ẢNH
# =========================
for plant in plant_types:
    plant_path = os.path.join(BASE_PATH, plant)

    disease_folders = sorted([
        d for d in os.listdir(plant_path)
        if os.path.isdir(os.path.join(plant_path, d))
    ])

    for disease_label in disease_folders:
        disease_path = os.path.join(plant_path, disease_label)
        files = [
            f for f in os.listdir(disease_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

        print(f"\n🔍 Đang xử lý nhãn bệnh: [{disease_label}]")

        count = 0
        unique_hashes = set()

        for file_name in tqdm(files, desc=disease_label, unit="img"):
            if count >= MAX_SAMPLES_PER_DISEASE:
                break

            img_path = os.path.join(disease_path, file_name)

            try:
                img = cv2.imread(img_path)

                if img is None:
                    continue

                if img.shape[0] < 50 or img.shape[1] < 50:
                    continue

                if np.std(img) < 10:
                    continue
 
                if np.mean(img[:, :10]) == np.mean(img[:, -10:]):
                    continue

                img_hash = hash(img.tobytes())
                if img_hash in unique_hashes:
                    continue
                unique_hashes.add(img_hash)

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                data.append(img)
                labels.append(disease_label)
                paths.append(img_path)

                count += 1

            except:
                continue

        print(f"✔️ Hoàn thành [{disease_label}] - lấy được {count} ảnh")

# =========================
# 4. CHUYỂN SANG NUMPY
# =========================
X = np.array(data, dtype='float32')
y = np.array(labels)
paths = np.array(paths)

print(f"\nTổng số ảnh sau xử lý: {len(X)}")

# =========================
# 5. VISUALIZATION
# =========================
label_counts = Counter(y)

plt.figure(figsize=(12, 5))
plt.bar(label_counts.keys(), label_counts.values())
plt.xticks(rotation=90)
plt.title("Phân bố số lượng ảnh theo nhãn bệnh")
plt.tight_layout()
plt.show()

def show_samples(X, y, n=6):
    plt.figure(figsize=(12, 6))
    indices = random.sample(range(len(X)), min(n, len(X)))

    for i, idx in enumerate(indices):
        plt.subplot(2, 3, i + 1)
        plt.imshow(X[idx].astype("uint8"))
        plt.title(y[idx])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

show_samples(X, y)

# =========================
# 6. ENCODE LABEL
# =========================
le = LabelEncoder()
y_encoded = le.fit_transform(y)

num_classes = len(le.classes_)
print(f"Số lớp bệnh: {num_classes}")

# =========================
# 7. CHIA DATASET (split cả paths)
# =========================
X_train, X_temp, y_train, y_temp, paths_train, paths_temp = train_test_split(
    X, y_encoded, paths,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

X_val, X_test, y_val, y_test, paths_val, paths_test = train_test_split(
    X_temp, y_temp, paths_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

print("\n📊 Kích thước dataset:")
print(f"Train: {len(X_train)}")
print(f"Validation: {len(X_val)}")
print(f"Test: {len(X_test)}")

# 7.1 Visualization split
labels_split = ['Train', 'Validation', 'Test']
sizes_split = [len(X_train), len(X_val), len(X_test)]

plt.figure(figsize=(6, 6))
plt.pie(sizes_split, labels=labels_split, autopct='%1.1f%%')
plt.title("Tỷ lệ chia dữ liệu")
plt.show()

# =========================
# 8. TẠO THƯ MỤC train / val / test
# =========================
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_split(X_split, y_split, paths_split, split_name):
    for img, label, original_path in zip(X_split, y_split, paths_split):
        label_name = le.inverse_transform([label])[0]

        save_dir = os.path.join(OUTPUT_DIR, split_name, label_name)
        os.makedirs(save_dir, exist_ok=True)

        filename = os.path.basename(original_path)
        save_path = os.path.join(save_dir, filename)

        # img hiện đang RGB -> đổi lại BGR để cv2.imwrite lưu đúng màu
        img_to_save = cv2.cvtColor(img.astype("uint8"), cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, img_to_save)

print("\n🚀 Đang tạo thư mục train / val / test...")

save_split(X_train, y_train, paths_train, "train")
save_split(X_val, y_val, paths_val, "val")
save_split(X_test, y_test, paths_test, "test")

print("✅ Đã tạo xong dataset mới tại:", OUTPUT_DIR)