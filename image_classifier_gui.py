# -*- coding: utf-8 -*-
# Import các thư viện cần thiết
import tkinter as tk  # Thư viện Tkinter để tạo giao diện đồ họa (GUI)
from tkinter import ttk  # ttk là bộ widget nâng cao, giúp giao diện đẹp và hiện đại hơn
from PIL import Image, ImageTk  # Thư viện Pillow (PIL) dùng để xử lý và hiển thị ảnh
import os  # Thư viện os để tương tác với hệ điều hành, ví dụ như đọc file và thư mục
import numpy as np  # Thư viện numpy cho các phép toán số học hiệu năng cao, đặc biệt là mảng đa chiều
import tensorflow as tf  # TensorFlow là thư viện mã nguồn mở cho máy học và deep learning
import threading  # Thư viện threading để xử lý các tác vụ chạy ngầm, tránh treo giao diện
import queue  # Thư viện queue để tạo hàng đợi, giúp giao tiếp an toàn giữa các luồng

# Import các thành phần cần thiết từ Keras (API của TensorFlow)
# Tải về hai mô hình đã được huấn luyện sẵn là ResNet50 và MobileNetV2
from tensorflow.keras.applications import ResNet50, MobileNetV2
# Import các hàm tiền xử lý và giải mã kết quả tương ứng cho mỗi mô hình
from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_input_resnet, decode_predictions as decode_predictions_resnet
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_input_mobilenet, decode_predictions as decode_predictions_mobilenet
# Import các hàm tiện ích để tải và chuyển đổi ảnh
from tensorflow.keras.utils import load_img, img_to_array

# Lớp chính của ứng dụng giao diện đồ họa
class ImageClassifierGUI:
    """
    Lớp này tạo ra một giao diện đồ họa để so sánh hai mô hình nhận dạng ảnh: ResNet50 và MobileNetV2.
    Giao diện cho phép người dùng xem ảnh và kết quả dự đoán từ cả hai mô hình.
    Việc nhận dạng ảnh được thực hiện trong một luồng riêng để không làm treo giao diện.
    """
    def __init__(self, master):
        """
        Hàm khởi tạo của lớp GUI.
        - master: Cửa sổ gốc của Tkinter.
        """
        self.master = master
        self.master.title("So sánh các mô hình nhận dạng ảnh")  # Đặt tiêu đề cho cửa sổ

        # --- Cấu hình Font chữ và Style ---
        # Sử dụng ttk.Style để giao diện trông nhất quán và dễ tùy chỉnh hơn
        style = ttk.Style()
        # Đặt font chữ lớn hơn cho các LabelFrame (tiêu đề "ResNet50", "MobileNetV2")
        style.configure("TLabelFrame.Label", font=("Helvetica", 16, "bold"))
        # Đặt font chữ lớn hơn cho các Label thường
        style.configure("TLabel", font=("Helvetica", 12))
        # Đặt font chữ lớn hơn cho các Button
        style.configure("TButton", font=("Helvetica", 12, "bold"))

        # --- Thiết lập đường dẫn và danh sách ảnh ---
        self.image_dir = "my_images"  # Thư mục chứa các ảnh cần nhận dạng
        # self.image_dir = "cat"
        # self.image_dir = "dog"
        # Lọc ra các file có đuôi ảnh hợp lệ (.jpg, .jpeg, .png) và tạo danh sách
        self.image_files = [f for f in os.listdir(self.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        self.current_image_index = 0  # Chỉ số của ảnh đang được hiển thị

        # --- Tải các mô hình ---
        # Tạo một dictionary để lưu trữ hai mô hình. 'weights="imagenet"' nghĩa là tải các trọng số đã được huấn luyện trên bộ dữ liệu ImageNet
        self.models = {
            'ResNet50': ResNet50(weights='imagenet'),
            'MobileNetV2': MobileNetV2(weights='imagenet')
        }
        # Dictionary chứa các hàm tiền xử lý tương ứng với mỗi mô hình
        self.preprocess_input_funcs = {
            'ResNet50': preprocess_input_resnet,
            'MobileNetV2': preprocess_input_mobilenet
        }
        # Dictionary chứa các hàm giải mã kết quả dự đoán
        self.decode_predictions_funcs = {
            'ResNet50': decode_predictions_resnet,
            'MobileNetV2': decode_predictions_mobilenet
        }

        # --- Thiết lập Queue để giao tiếp giữa các luồng ---
        # Queue này sẽ nhận kết quả từ luồng nhận dạng ảnh và chuyển đến luồng chính (GUI)
        self.result_queue = queue.Queue()

        # --- Tạo giao diện ---
        self.create_widgets()
        # Tải ảnh đầu tiên và bắt đầu quá trình nhận dạng
        self.load_image_and_classify()
        # Bắt đầu kiểm tra queue để cập nhật kết quả lên giao diện
        self.master.after(100, self.process_queue)

    def create_widgets(self):
        """
        Hàm này tạo và sắp xếp tất cả các widget (thành phần giao diện) trong cửa sổ.
        """
        # --- Frame chính ---
        # Frame là một container để nhóm các widget khác lại với nhau
        main_frame = ttk.Frame(self.master)
        # pack() là một cách để sắp xếp widget. padx, pady là khoảng cách lề. fill=tk.BOTH và expand=True giúp frame tự co giãn theo cửa sổ
        main_frame.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

        # Cấu hình grid để hai cột chứa kết quả có chiều rộng bằng nhau
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)

        # --- Khung hiển thị cho ResNet50 ---
        # LabelFrame là một frame có tiêu đề
        self.resnet_frame = ttk.LabelFrame(main_frame, text="ResNet50")
        # grid() là một cách khác để sắp xếp widget, theo dạng hàng và cột. sticky="nsew" giúp widget lấp đầy ô grid
        self.resnet_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        # --- Khung hiển thị cho MobileNetV2 ---
        self.mobilenet_frame = ttk.LabelFrame(main_frame, text="MobileNetV2")
        self.mobilenet_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        # --- Các widget con bên trong khung ResNet50 ---
        # Label để hiển thị dự đoán chính (top 1) với font lớn và đậm
        self.resnet_header = ttk.Label(self.resnet_frame, text="Đang xử lý...", font=("Helvetica", 18, "bold"), anchor='center')
        self.resnet_header.pack(pady=10, fill=tk.X)
        # Label để hiển thị ảnh
        self.resnet_image_label = ttk.Label(self.resnet_frame, anchor='center')
        self.resnet_image_label.pack(pady=10, fill=tk.BOTH, expand=True)
        # Label để hiển thị 3 dự đoán hàng đầu
        self.resnet_results_label = ttk.Label(self.resnet_frame, text="Top 3 Predictions:\n", justify=tk.LEFT, font=("Helvetica", 14))
        self.resnet_results_label.pack(pady=10, fill=tk.X)

        # --- Các widget con bên trong khung MobileNetV2 ---
        self.mobilenet_header = ttk.Label(self.mobilenet_frame, text="Đang xử lý...", font=("Helvetica", 18, "bold"), anchor='center')
        self.mobilenet_header.pack(pady=10, fill=tk.X)
        self.mobilenet_image_label = ttk.Label(self.mobilenet_frame, anchor='center')
        self.mobilenet_image_label.pack(pady=10, fill=tk.BOTH, expand=True)
        self.mobilenet_results_label = ttk.Label(self.mobilenet_frame, text="Top 3 Predictions:\n", justify=tk.LEFT, font=("Helvetica", 14))
        self.mobilenet_results_label.pack(pady=10, fill=tk.X)

        # --- Frame chính chứa các controls ---
        self.bottom_frame = ttk.Frame(self.master)
        self.bottom_frame.pack(pady=20, fill=tk.X)

        # --- Frame chứa các nút chọn thư mục (bên trái) ---
        self.directory_frame = ttk.LabelFrame(self.bottom_frame, text="Chọn thư mục ảnh")
        self.directory_frame.pack(side=tk.LEFT, padx=(0, 20))

        # Nút chuyển sang thư mục chó
        self.dog_button = ttk.Button(self.directory_frame, text="Chó", command=lambda: self.change_directory("dog"))
        self.dog_button.grid(row=0, column=0, padx=5, pady=5)

        # Nút chuyển sang thư mục mèo
        self.cat_button = ttk.Button(self.directory_frame, text="Mèo", command=lambda: self.change_directory("cat"))
        self.cat_button.grid(row=0, column=1, padx=5, pady=5)

        # Nút chuyển sang thư mục khác
        self.other_button = ttk.Button(self.directory_frame, text="Khác", command=lambda: self.change_directory("my_images"))
        self.other_button.grid(row=0, column=2, padx=5, pady=5)

        # Label hiển thị thư mục hiện tại (dưới các nút chọn thư mục)
        self.current_dir_label = ttk.Label(self.directory_frame, text=f"Thư mục hiện tại: {self.image_dir}", font=("Helvetica", 10, "italic"))
        self.current_dir_label.grid(row=1, column=0, columnspan=3, pady=(5, 0))

        # --- Frame chứa các nút điều hướng ảnh (bên phải) ---
        self.controls_frame = ttk.LabelFrame(self.bottom_frame, text="Điều hướng ảnh")
        self.controls_frame.pack(side=tk.RIGHT, padx=(20, 0))

        # Nút "Ảnh trước"
        self.prev_button = ttk.Button(self.controls_frame, text="<< Ảnh trước", command=self.prev_image)
        self.prev_button.grid(row=0, column=0, padx=10, pady=5)

        # Nút "Ảnh tiếp theo"
        self.next_button = ttk.Button(self.controls_frame, text="Ảnh tiếp theo >>", command=self.next_image)
        self.next_button.grid(row=0, column=1, padx=10, pady=5)
    
    def crop_and_resize(self, img, size=(400, 400)):
        """
        Crop ảnh về tỷ lệ 1:1 (hình vuông) từ tâm và resize về kích thước mong muốn.
        """
        # Lấy kích thước ảnh gốc
        width, height = img.size
        
        # Nếu đã là hình vuông, chỉ cần resize
        if width == height:
            return img.resize(size, Image.LANCZOS)
        
        # Crop ảnh từ tâm để có tỷ lệ 1:1
        if width > height:
            # Ảnh rộng hơn cao
            left = (width - height) / 2
            right = (width + height) / 2
            top = 0
            bottom = height
            img = img.crop((left, top, right, bottom))
        else:
            # Ảnh cao hơn rộng
            left = 0
            right = width
            top = (height - width) / 2
            bottom = (height + width) / 2
            img = img.crop((left, top, right, bottom))
            
        # Resize ảnh đã crop về kích thước mục tiêu
        return img.resize(size, Image.LANCZOS)

    def load_image_and_classify(self):
        """
        Tải ảnh hiện tại, hiển thị nó lên giao diện và bắt đầu một luồng mới để nhận dạng ảnh.
        """
        # Nếu không có ảnh nào trong thư mục, hiển thị thông báo
        if not self.image_files:
            self.resnet_image_label.config(text="Không tìm thấy ảnh.")
            self.mobilenet_image_label.config(text="Không tìm thấy ảnh.")
            return

        # Lấy đường dẫn đầy đủ của ảnh hiện tại
        img_path = os.path.join(self.image_dir, self.image_files[self.current_image_index])
        
        # Mở ảnh bằng Pillow
        img = Image.open(img_path)
        
        # Crop và resize ảnh về kích thước cố định (400x400)
        img_cropped = self.crop_and_resize(img)
        photo = ImageTk.PhotoImage(img_cropped)

        # Cập nhật ảnh lên cả hai khung
        self.resnet_image_label.config(image=photo)
        self.resnet_image_label.image = photo  # Giữ một tham chiếu đến ảnh để không bị garbage collector xóa mất
        self.mobilenet_image_label.config(image=photo)
        self.mobilenet_image_label.image = photo

        # Reset các label kết quả về trạng thái "Đang xử lý..."
        self.reset_labels()

        # --- Bắt đầu luồng nhận dạng ảnh ---
        # Tạo một luồng mới (thread) để chạy hàm classify_image_background
        # Điều này giúp giao diện không bị "đơ" trong khi mô hình đang xử lý
        # args truyền các tham số cần thiết cho hàm
        classification_thread = threading.Thread(target=self.classify_image_background, args=(img_path,), daemon=True)
        classification_thread.start() # Bắt đầu chạy luồng

    def classify_image_background(self, img_path):
        """
        Hàm này chạy trong một luồng riêng.
        Nó thực hiện việc nhận dạng ảnh cho cả hai mô hình và đưa kết quả vào queue.
        - img_path: Đường dẫn đến ảnh cần nhận dạng.
        """
        try:
            # Chuẩn bị ảnh cho mô hình: tải ảnh với kích thước 224x224 (kích thước đầu vào chuẩn của nhiều mô hình)
            img = load_img(img_path, target_size=(224, 224))
            # Chuyển ảnh thành một mảng numpy
            x = img_to_array(img)
            # Thêm một chiều mới vào mảng (batch dimension), vì mô hình mong đợi một lô ảnh, dù chỉ có 1 ảnh
            x = np.expand_dims(x, axis=0)

            # Lặp qua từng mô hình để thực hiện nhận dạng
            for model_name in self.models.keys():
                model = self.models[model_name]
                preprocess_input = self.preprocess_input_funcs[model_name]
                decode_predictions = self.decode_predictions_funcs[model_name]

                # Tiền xử lý ảnh theo cách mà mô hình đó yêu cầu
                x_preprocessed = preprocess_input(x.copy())
                
                # Thực hiện dự đoán
                preds = model.predict(x_preprocessed)
                # Giải mã kết quả dự đoán, lấy 3 kết quả hàng đầu
                decoded = decode_predictions(preds, top=3)[0]

                # Đưa kết quả vào queue để luồng chính có thể đọc và cập nhật giao diện
                # Mỗi item trong queue là một tuple: (tên mô hình, kết quả đã giải mã)
                self.result_queue.put((model_name, decoded))
        except Exception as e:
            # Nếu có lỗi, cũng đưa thông báo lỗi vào queue
            self.result_queue.put(('error', str(e)))

    def process_queue(self):
        """
        Kiểm tra queue định kỳ để xem có kết quả mới không.
        Nếu có, cập nhật giao diện. Hàm này được gọi liên tục bằng self.master.after().
        """
        try:
            # Lấy một item từ queue. get_nowait() sẽ báo lỗi nếu queue rỗng, nên ta bắt lỗi Empty
            model_name, result = self.result_queue.get_nowait()

            if model_name == 'error':
                # Xử lý trường hợp có lỗi xảy ra trong luồng nhận dạng
                print(f"Lỗi nhận dạng ảnh: {result}")
                self.resnet_header.config(text="Lỗi")
                self.mobilenet_header.config(text="Lỗi")
                return

            # Xác định các label cần cập nhật dựa trên tên mô hình
            if model_name == 'ResNet50':
                header_label = self.resnet_header
                results_label = self.resnet_results_label
            else:
                header_label = self.mobilenet_header
                results_label = self.mobilenet_results_label

            # --- Cập nhật giao diện với kết quả mới ---
            # Lấy dự đoán hàng đầu (top 1)
            top_prediction = result[0]
            # Cập nhật header với tên nhãn và độ tin cậy
            header_label.config(text=f"{top_prediction[1]} ({top_prediction[2]*100:.2f}%)")

            # Tạo chuỗi văn bản cho 3 dự đoán hàng đầu
            result_text = "Top 3 Predictions:\n"
            for i, (imagenet_id, label, prob) in enumerate(result):
                result_text += f"{i+1}. {label}: {prob*100:.2f}%\n"
            
            # Cập nhật label kết quả chi tiết
            results_label.config(text=result_text)

        except queue.Empty:
            # Nếu queue rỗng, không làm gì cả
            pass
        finally:
            # Lên lịch để chạy lại hàm này sau 100ms
            self.master.after(100, self.process_queue)

    def reset_labels(self):
        """
        Reset các label về trạng thái ban đầu trong khi chờ kết quả nhận dạng mới.
        """
        self.resnet_header.config(text="Đang xử lý...")
        self.mobilenet_header.config(text="Đang xử lý...")
        self.resnet_results_label.config(text="Top 3 Predictions:\n")
        self.mobilenet_results_label.config(text="Top 3 Predictions:\n")

    def next_image(self):
        """
        Chuyển sang ảnh tiếp theo trong danh sách.
        """
        # Tăng chỉ số ảnh, quay về 0 nếu đến ảnh cuối cùng
        self.current_image_index = (self.current_image_index + 1) % len(self.image_files)
        # Tải ảnh mới và bắt đầu nhận dạng
        self.load_image_and_classify()

    def prev_image(self):
        """
        Quay về ảnh trước đó trong danh sách.
        """
        # Giảm chỉ số ảnh, quay về ảnh cuối nếu đang ở ảnh đầu tiên
        self.current_image_index = (self.current_image_index - 1 + len(self.image_files)) % len(self.image_files)
        # Tải ảnh mới và bắt đầu nhận dạng
        self.load_image_and_classify()

    def change_directory(self, new_dir):
        """
        Thay đổi thư mục ảnh và cập nhật danh sách ảnh.
        - new_dir: Tên thư mục mới (dog, cat, my_images)
        """
        # Kiểm tra xem thư mục có tồn tại không
        if not os.path.exists(new_dir):
            print(f"Thư mục {new_dir} không tồn tại!")
            return
            
        # Cập nhật đường dẫn thư mục
        self.image_dir = new_dir
        
        # Cập nhật danh sách ảnh trong thư mục mới
        self.image_files = [f for f in os.listdir(self.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        
        # Reset chỉ số ảnh về 0
        self.current_image_index = 0
        
        # Cập nhật label hiển thị thư mục hiện tại
        self.current_dir_label.config(text=f"Thư mục hiện tại: {self.image_dir}")
        
        # Tải ảnh đầu tiên của thư mục mới
        self.load_image_and_classify()
        
        print(f"Đã chuyển sang thư mục: {new_dir} với {len(self.image_files)} ảnh")

# --- Điểm khởi chạy của ứng dụng ---
if __name__ == "__main__":
    # Tạo cửa sổ chính của Tkinter
    root = tk.Tk()
    # Tạo một instance của lớp giao diện
    app = ImageClassifierGUI(root)
    # Bắt đầu vòng lặp sự kiện chính của Tkinter để hiển thị cửa sổ và chờ tương tác của người dùng
    root.mainloop()
