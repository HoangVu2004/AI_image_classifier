import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import time

from PIL import Image
from tensorflow.keras.applications import ResNet50 # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions # type: ignore
from tensorflow.keras.utils import load_img, img_to_array # type: ignore

# Tải mô hình tiền huấn luyện
model = ResNet50(weights='imagenet')

# Tạo thư mục để lưu ảnh đã phân loại
output_dir = "classified_images_resnet"
os.makedirs(output_dir, exist_ok=True)

# Hàm phân loại ảnh
def classify_image(img_path):
    start_time = time.time()
    img = load_img(img_path, target_size=(224, 224))  # Dùng load_img từ keras.utils
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    preds = model.predict(x)
    decoded = decode_predictions(preds, top=3)[0]

    # Hiển thị ảnh và nhãn dự đoán
    plt.imshow(Image.open(img_path))
    plt.axis('off')
    plt.title(f"{decoded[0][1]} ({decoded[0][2]*100:.2f}%)")
    
    # Lưu ảnh thay vì hiển thị
    original_filename = os.path.basename(img_path)
    new_filename = f"{decoded[0][1]}_{original_filename}"
    plt.savefig(os.path.join(output_dir, new_filename))
    plt.close() # Đóng plot để giải phóng bộ nhớ

    print("Top 3 nhãn dự đoán:")
    for i, (imagenet_id, label, prob) in enumerate(decoded):
        print(f"{i+1}. {label}: {prob*100:.2f}%")
    
    end_time = time.time()
    print(f"Classification time: {end_time - start_time:.2f} seconds")

# Lặp qua thư mục ảnh
image_dir = "my_images"
for file in os.listdir(image_dir):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        print(f"\nPhân loại ảnh: {file}")
        classify_image(os.path.join(image_dir, file))