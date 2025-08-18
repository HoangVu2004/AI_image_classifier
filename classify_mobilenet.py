# -*- coding: utf-8 -*-
# Import các thư viện cần thiết
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import os
import numpy as np
import tensorflow as tf
import threading
import queue

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.utils import load_img, img_to_array

class MobileNetClassifierGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("MobileNetV2 Image Classifier")

        style = ttk.Style()
        style.configure("TLabelFrame.Label", font=("Helvetica", 16, "bold"))
        style.configure("TLabel", font=("Helvetica", 12))
        style.configure("TButton", font=("Helvetica", 12, "bold"))

        self.image_dir = "dog"
        # self.image_dir = "cat"
        self.image_files = [f for f in os.listdir(self.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        self.current_image_index = 0

        self.model = MobileNetV2(weights='imagenet')
        self.preprocess_input = preprocess_input
        self.decode_predictions = decode_predictions

        self.result_queue = queue.Queue()

        self.create_widgets()
        self.load_image_and_classify()
        self.master.after(100, self.process_queue)

    def create_widgets(self):
        main_frame = ttk.Frame(self.master)
        main_frame.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

        self.mobilenet_frame = ttk.LabelFrame(main_frame, text="MobileNetV2")
        self.mobilenet_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        self.mobilenet_header = ttk.Label(self.mobilenet_frame, text="Đang xử lý...", font=("Helvetica", 18, "bold"), anchor='center')
        self.mobilenet_header.pack(pady=10, fill=tk.X)
        self.mobilenet_image_label = ttk.Label(self.mobilenet_frame, anchor='center')
        self.mobilenet_image_label.pack(pady=10, fill=tk.BOTH, expand=True)
        self.mobilenet_results_label = ttk.Label(self.mobilenet_frame, text="Top 3 Predictions:\n", justify=tk.LEFT, font=("Helvetica", 14))
        self.mobilenet_results_label.pack(pady=10, fill=tk.X)

        self.controls_frame = ttk.Frame(self.master)
        self.controls_frame.pack(pady=20)

        self.prev_button = ttk.Button(self.controls_frame, text="<< Ảnh trước", command=self.prev_image)
        self.prev_button.grid(row=0, column=0, padx=20)

        self.next_button = ttk.Button(self.controls_frame, text="Ảnh tiếp theo >>", command=self.next_image)
        self.next_button.grid(row=0, column=1, padx=20)

    def crop_and_resize(self, img, size=(400, 400)):
        width, height = img.size
        if width == height:
            return img.resize(size, Image.LANCZOS)
        
        if width > height:
            left = (width - height) / 2
            right = (width + height) / 2
            top = 0
            bottom = height
            img = img.crop((left, top, right, bottom))
        else:
            left = 0
            right = width
            top = (height - width) / 2
            bottom = (height + width) / 2
            img = img.crop((left, top, right, bottom))
            
        return img.resize(size, Image.LANCZOS)

    def load_image_and_classify(self):
        if not self.image_files:
            self.mobilenet_image_label.config(text="Không tìm thấy ảnh.")
            return

        img_path = os.path.join(self.image_dir, self.image_files[self.current_image_index])
        
        img = Image.open(img_path)
        img_cropped = self.crop_and_resize(img)
        photo = ImageTk.PhotoImage(img_cropped)

        self.mobilenet_image_label.config(image=photo)
        self.mobilenet_image_label.image = photo

        self.reset_labels()

        classification_thread = threading.Thread(target=self.classify_image_background, args=(img_path,), daemon=True)
        classification_thread.start()

    def classify_image_background(self, img_path):
        try:
            img = load_img(img_path, target_size=(224, 224))
            x = img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x_preprocessed = self.preprocess_input(x.copy())
            
            preds = self.model.predict(x_preprocessed)
            decoded = self.decode_predictions(preds, top=3)[0]

            self.result_queue.put(('MobileNetV2', decoded))
        except Exception as e:
            self.result_queue.put(('error', str(e)))

    def process_queue(self):
        try:
            model_name, result = self.result_queue.get_nowait()

            if model_name == 'error':
                print(f"Lỗi nhận dạng ảnh: {result}")
                self.mobilenet_header.config(text="Lỗi")
                return

            header_label = self.mobilenet_header
            results_label = self.mobilenet_results_label

            top_prediction = result[0]
            header_label.config(text=f"{top_prediction[1]} ({top_prediction[2]*100:.2f}%)")

            result_text = "Top 3 Predictions:\n"
            for i, (imagenet_id, label, prob) in enumerate(result):
                result_text += f"{i+1}. {label}: {prob*100:.2f}%\n"
            
            results_label.config(text=result_text)

        except queue.Empty:
            pass
        finally:
            self.master.after(100, self.process_queue)

    def reset_labels(self):
        self.mobilenet_header.config(text="Đang xử lý...")
        self.mobilenet_results_label.config(text="Top 3 Predictions:\n")

    def next_image(self):
        self.current_image_index = (self.current_image_index + 1) % len(self.image_files)
        self.load_image_and_classify()

    def prev_image(self):
        self.current_image_index = (self.current_image_index - 1 + len(self.image_files)) % len(self.image_files)
        self.load_image_and_classify()

if __name__ == "__main__":
    root = tk.Tk()
    app = MobileNetClassifierGUI(root)
    root.mainloop()
