import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, MobileNetV2 # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_input_resnet, decode_predictions as decode_predictions_resnet # type: ignore
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_input_mobilenet, decode_predictions as decode_predictions_mobilenet # type: ignore
from tensorflow.keras.utils import load_img, img_to_array # type: ignore

class ImageClassifierGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Image Classifier Comparison")

        self.image_dir = "my_images"
        self.image_files = [f for f in os.listdir(self.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        self.current_image_index = 0

        self.models = {
            'ResNet50': ResNet50(weights='imagenet'),
            'MobileNetV2': MobileNetV2(weights='imagenet')
        }
        self.preprocess_input_funcs = {
            'ResNet50': preprocess_input_resnet,
            'MobileNetV2': preprocess_input_mobilenet
        }
        self.decode_predictions_funcs = {
            'ResNet50': decode_predictions_resnet,
            'MobileNetV2': decode_predictions_mobilenet
        }

        self.create_widgets()
        self.load_image()

    def create_widgets(self):
        # Main frame
        main_frame = ttk.Frame(self.master)
        main_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        # Comparison frames
        self.resnet_frame = ttk.LabelFrame(main_frame, text="ResNet50")
        self.resnet_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        
        self.mobilenet_frame = ttk.LabelFrame(main_frame, text="MobileNetV2")
        self.mobilenet_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)

        # ResNet50 widgets
        self.resnet_header = ttk.Label(self.resnet_frame, text="", font=("Helvetica", 12, "bold"))
        self.resnet_header.pack(pady=5)
        self.resnet_image_label = ttk.Label(self.resnet_frame)
        self.resnet_image_label.pack(pady=5)
        self.resnet_results_label = ttk.Label(self.resnet_frame, text="Predictions:")
        self.resnet_results_label.pack(pady=5)

        # MobileNetV2 widgets
        self.mobilenet_header = ttk.Label(self.mobilenet_frame, text="", font=("Helvetica", 12, "bold"))
        self.mobilenet_header.pack(pady=5)
        self.mobilenet_image_label = ttk.Label(self.mobilenet_frame)
        self.mobilenet_image_label.pack(pady=5)
        self.mobilenet_results_label = ttk.Label(self.mobilenet_frame, text="Predictions:")
        self.mobilenet_results_label.pack(pady=5)

        # Controls frame
        self.controls_frame = ttk.Frame(self.master)
        self.controls_frame.pack(pady=10)

        self.prev_button = ttk.Button(self.controls_frame, text="<< Previous", command=self.prev_image)
        self.prev_button.grid(row=0, column=0, padx=20)

        self.next_button = ttk.Button(self.controls_frame, text="Next >>", command=self.next_image)
        self.next_button.grid(row=0, column=1, padx=20)

    def load_image(self):
        if not self.image_files:
            self.resnet_image_label.config(text="No images found.")
            self.mobilenet_image_label.config(text="No images found.")
            return

        img_path = os.path.join(self.image_dir, self.image_files[self.current_image_index])
        
        # Load and display the image, resized to 400x400
        img = Image.open(img_path)
        img = img.resize((400, 400), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        self.resnet_image_label.config(image=photo)
        self.resnet_image_label.image = photo
        self.mobilenet_image_label.config(image=photo)
        self.mobilenet_image_label.image = photo

        self.classify_and_display(img_path)

    def classify_and_display(self, img_path):
        # ResNet50
        self.classify_for_model(img_path, 'ResNet50', self.resnet_header, self.resnet_results_label)
        # MobileNetV2
        self.classify_for_model(img_path, 'MobileNetV2', self.mobilenet_header, self.mobilenet_results_label)

    def classify_for_model(self, img_path, model_name, header_label, results_label):
        model = self.models[model_name]
        preprocess_input = self.preprocess_input_funcs[model_name]
        decode_predictions = self.decode_predictions_funcs[model_name]

        img = load_img(img_path, target_size=(224, 224))
        x = img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        preds = model.predict(x)
        decoded = decode_predictions(preds, top=3)[0]

        # Set header
        top_prediction = decoded[0]
        header_label.config(text=f"{top_prediction[1]} ({top_prediction[2]*100:.2f}%)")

        # Set detailed results
        result_text = "Top 3 Predictions:\n"
        for i, (imagenet_id, label, prob) in enumerate(decoded):
            result_text += f"{i+1}. {label}: {prob*100:.2f}%\n"
        
        results_label.config(text=result_text)

    def next_image(self):
        self.current_image_index = (self.current_image_index + 1) % len(self.image_files)
        self.load_image()

    def prev_image(self):
        self.current_image_index = (self.current_image_index - 1 + len(self.image_files)) % len(self.image_files)
        self.load_image()

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageClassifierGUI(root)
    root.mainloop()