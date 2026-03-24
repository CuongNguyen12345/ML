import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array
from tkinter import Tk, filedialog

# =========================
# 1. CẤU HÌNH
# =========================
MODEL_PATH = r"E:\ML\mobilenetv3_plant_disease.keras"
DATASET_DIR = r"E:\ML\Processed_Dataset"
IMG_SIZE = (224, 224)

# =========================
# 2. LẤY DANH SÁCH CLASS
# =========================
train_dir = os.path.join(DATASET_DIR, "train")
class_names = sorted([
    d for d in os.listdir(train_dir)
    if os.path.isdir(os.path.join(train_dir, d))
])

print("Danh sách lớp:")
for i, name in enumerate(class_names):
    print(f"{i}: {name}")

# =========================
# 3. LOAD MODEL
# =========================
print("\nĐang load mô hình...")
model = load_model(MODEL_PATH)
print("✅ Load model thành công")

# =========================
# 4. CHỌN ẢNH TỪ MÁY
# =========================
root = Tk()
root.withdraw()  # Ẩn cửa sổ chính Tkinter

file_path = filedialog.askopenfilename(
    title="Chọn 1 ảnh để dự đoán",
    filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
)

if not file_path:
    print("❌ Bạn chưa chọn ảnh")
    exit()

print(f"\nẢnh đã chọn: {file_path}")

# =========================
# 5. TIỀN XỬ LÝ ẢNH
# =========================
img = load_img(file_path, target_size=IMG_SIZE)
img_array = img_to_array(img)
img_display = img_array.astype("uint8")  # để hiển thị

img_array = np.expand_dims(img_array, axis=0)
img_array = preprocess_input(img_array)

# =========================
# 6. DỰ ĐOÁN
# =========================
pred_probs = model.predict(img_array, verbose=0)
pred_index = np.argmax(pred_probs, axis=1)[0]
confidence = float(np.max(pred_probs)) * 100
pred_label = class_names[pred_index]

print("\n✅ Kết quả dự đoán:")
print(f"Nhãn dự đoán: {pred_label}")
print(f"Độ tin cậy: {confidence:.2f}%")

# In top-3 dự đoán
top3_indices = np.argsort(pred_probs[0])[::-1][:3]
print("\nTop 3 dự đoán:")
for rank, idx in enumerate(top3_indices, start=1):
    print(f"{rank}. {class_names[idx]} - {pred_probs[0][idx] * 100:.2f}%")

# =========================
# 7. HIỂN THỊ ẢNH + KẾT QUẢ
# =========================
plt.figure(figsize=(6, 6))
plt.imshow(img_display.astype("uint8"))
plt.title(f"Pred: {pred_label}\nConfidence: {confidence:.2f}%")
plt.axis("off")
plt.tight_layout()
plt.show()