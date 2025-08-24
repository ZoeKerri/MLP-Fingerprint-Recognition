import pygame
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image
import os
import cv2
from skimage.feature import hog, local_binary_pattern
from tensorflow.keras.models import load_model
import joblib

# Khởi tạo pygame
pygame.init()

# Kích thước màn hình
screen = pygame.display.set_mode((600, 450))
pygame.display.set_caption("Phân loại vân tay MLP")

# Màu sắc
WHITE = (255, 255, 255)
GRAY = (220, 220, 220)
BLACK = (0, 0, 0)
HOVER_COLOR = (180, 180, 180)  # Màu khi hover

# Biến để lưu trạng thái
uploaded_image = None
image_name = ""  # Biến lưu tên hình ảnh
image_full_path = ""  # Biến lưu đường dẫn đầy đủ của ảnh
classification_result = "Chưa có kết quả"
selected_folder = None  # Biến để lưu đường dẫn thư mục chọn
image_files = []  # Danh sách chứa các tệp hình ảnh trong thư mục
current_image_index = 0  # Chỉ số hình ảnh hiện tại

# Load mô hình và scaler đã huấn luyện
try:
    # scaler_hog = joblib.load("TrainMLP/HOG100Label/scaler.pkl")
    # model_hog = load_model("MLP_HOG_Model/hog_mlp_model.h5")
    scaler_lbp = joblib.load("TrainMLP/LBP100Label/scaler.pkl")
    model_lbp = load_model("MLP_LBP_Model/lbp_mlp_model.h5")
except FileNotFoundError as e:
    print(f"Lỗi: Không tìm thấy tệp: {e}")
    exit()
except Exception as e:
    print(f"Lỗi khi tải mô hình hoặc scaler: {e}")
    exit()


def extract_lbp_features(img_gray, P=8, R=1):
    lbp = local_binary_pattern(img_gray, P, R, method='default')
    (hist, _) = np.histogram(lbp.ravel(),
                             bins=256,        
                             range=(0, 256))   #tạo vector histogram cho 256 giá trị của kênh màu
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)  # Normalize histogram
    return hist

# Hàm tải ảnh
def upload_image():
    global uploaded_image, image_name, image_full_path, classification_result
    root = tk.Tk()
    root.withdraw()  # Ẩn cửa sổ chính Tkinter
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.bmp")])
    if file_path:
        uploaded_image = pygame.image.load(file_path)
        uploaded_image = pygame.transform.scale(uploaded_image, (176, 190))
        image_name = os.path.basename(file_path)  # Lưu chỉ tên tệp
        image_full_path = file_path  # Lưu đường dẫn đầy đủ
        classification_result = "Chưa có kết quả"
    else:
        uploaded_image = None
        image_name = ""
        image_full_path = ""
        classification_result = "Chưa có kết quả"

# Hàm tải thư mục và lấy danh sách hình ảnh
def upload_folder():
    global selected_folder, image_files, current_image_index, classification_result, image_name
    root = tk.Tk()
    root.withdraw()  # Ẩn cửa sổ chính Tkinter
    folder_path = filedialog.askdirectory()
    if folder_path:
        selected_folder = folder_path

        # Lấy danh sách các hình ảnh trong thư mục và sắp xếp theo ngày sửa đổi
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.bmp'))]

        # Sắp xếp hình ảnh theo ngày sửa đổi
        image_files = sorted(image_files, key=lambda f: os.path.getmtime(os.path.join(folder_path, f)))

        if image_files:
            current_image_index = 0  # Đặt lại chỉ số hình ảnh về 0
            load_image()  # Tải hình ảnh đầu tiên
            classification_result = "Chưa có kết quả"
        else:
            uploaded_image = None
            image_name = ""
            classification_result = "Không có ảnh .bmp trong thư mục"

# Hàm tải hình ảnh hiện tại từ danh sách
def load_image():
    global uploaded_image, image_name, classification_result
    if image_files and selected_folder:
        file_path = os.path.join(selected_folder, image_files[current_image_index])
        try:
            uploaded_image = pygame.image.load(file_path)
            uploaded_image = pygame.transform.scale(uploaded_image, (176, 190))
            image_name = image_files[current_image_index]
            classification_result = "Chưa có kết quả"
        except pygame.error as e:
            print(f"Lỗi khi tải ảnh: {file_path} - {e}")
            uploaded_image = None
            image_name = ""
            classification_result = f"Lỗi tải ảnh: {os.path.basename(file_path)}"

# Hàm chạy thuật toán và hiển thị 3 kết quả hàng đầu
def run_algorithm():
    global classification_result

    if uploaded_image and image_name:
        try:
            # Lấy đường dẫn đầy đủ đến ảnh
            if selected_folder:
                img_path = os.path.join(selected_folder, image_name)
            else:
                # Tìm kiếm ảnh nếu chỉ tải một lần
                img_path = image_full_path
                if img_path == "":
                    classification_result = f"Lỗi: Không tìm thấy ảnh '{image_name}'"
                    return

            # Đọc ảnh bằng PIL
            img_pil = Image.open(img_path)
            width, height = img_pil.size

            # Cắt ảnh một phần nhỏ để tránh viền (tuỳ chỉnh tuỳ dữ liệu)
            crop_area = (2, 2, width - 4, height - 4)
            img_cropped = img_pil.crop(crop_area)
            img_array = np.array(img_cropped)

            # Chuyển ảnh sang xám nếu có 3 kênh màu
            if len(img_array.shape) == 3:
                img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                img_gray = img_array

            # Trích xuất HOG
            features = hog(img_gray, orientations=8, pixels_per_cell=(8, 8),
                           cells_per_block=(2, 2), visualize=False, channel_axis=None)

            # # Chuẩn hóa và dự đoán cho HOG mlp model
            # features_scaled = scaler_hog.transform([features])
            # prediction = model_hog.predict(features_scaled)[0]  # 
            # hog_top_3_indices = np.argsort(prediction)[::-1][:3]
            # hog_top_3_probabilities = prediction[hog_top_3_indices]

            #Trích xuất LBP
            lbp_features = extract_lbp_features(img_gray, P=8, R=1)

            lbp_features_scaled = scaler_lbp.transform([lbp_features])
            lbp_prediction = model_lbp.predict(lbp_features_scaled)[0]  # Dự đoán với mô hình LBP
            lbp_top_3_indices = np.argsort(lbp_prediction)[::-1][:3]
            lbp_top_3_probabilities = lbp_prediction[lbp_top_3_indices]

            classification_result = ""
            for i in range(3):
                # classification_result += f"{i+1}. ID = {hog_top_3_indices[i]+1} - Tỉ lệ: {hog_top_3_probabilities[i]*100:.2f}%\n"
                classification_result += f"{i+1}. ID = {lbp_top_3_indices[i]+1} - Tỉ lệ: {lbp_top_3_probabilities[i]*100:.2f}%\n"

        except FileNotFoundError:
            classification_result = f"Lỗi: Không tìm thấy ảnh '{image_name}'"
        except Exception as e:
            classification_result = f"Lỗi xử lý ảnh: {str(e)}"
    else:
        classification_result = "Chưa có hình ảnh để phân loại"

# Tải phông chữ tùy chỉnh
font_path = "TrainMLP/NotoSans-Regular.ttf"
try:
    font = pygame.font.Font(font_path, 24)  # Phông chữ cho tiêu đề
    button_font = pygame.font.Font(font_path, 20)  # Phông chữ cho các nút
    result_font = pygame.font.Font(font_path, 20)  # Phông chữ cho kết quả
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy phông chữ '{font_path}'. Đảm bảo tệp tồn tại.")
    exit()

# Vòng lặp chính
running = True
while running:
    screen.fill(WHITE)
    prefix_surf = font.render("Hình ảnh: ", True, (255, 0, 0))
    screen.blit(prefix_surf, (50, 10))

    # 1) Hiển thị tên file phía trên khung ảnh
    if image_name:
        basename = os.path.basename(image_name)
        prefix_surf = font.render("Hình ảnh: ", True, (255, 0, 0))
        name_surf = font.render(basename, True, BLACK)
        x, y = 50, 10
        screen.blit(prefix_surf, (x, y))
        screen.blit(name_surf, (x + prefix_surf.get_width(), y))

    # 2) Vẽ ô hình ảnh
    pygame.draw.rect(screen, BLACK, (80, 50, 176, 190), 2)
    if uploaded_image:
        screen.blit(uploaded_image, (80, 50))

    # 3) Vẽ các nút
    button_1_rect = pygame.Rect(360, 50, 180, 50)  # Nút tải hình ảnh
    button_3_rect = pygame.Rect(360, 190, 180, 50)  # Nút tải thư mục
    button_2_rect = pygame.Rect(360, 120, 180, 50)  # Nút chạy thuật toán
    prev_button_rect = pygame.Rect(30, 115, 40, 40)  # Nút "Previous"
    next_button_rect = pygame.Rect(266, 115, 40, 40)  # Nút "Next"

    # Kiểm tra hover và vẽ nút
    mouse_pos = pygame.mouse.get_pos()
    if button_1_rect.collidepoint(mouse_pos):
        pygame.draw.rect(screen, HOVER_COLOR, button_1_rect)
    else:
        pygame.draw.rect(screen, GRAY, button_1_rect)

    if button_2_rect.collidepoint(mouse_pos):
        pygame.draw.rect(screen, HOVER_COLOR, button_2_rect)
    else:
        pygame.draw.rect(screen, GRAY, button_2_rect)

    if button_3_rect.collidepoint(mouse_pos):
        pygame.draw.rect(screen, HOVER_COLOR, button_3_rect)
    else:
        pygame.draw.rect(screen, GRAY, button_3_rect)

    if prev_button_rect.collidepoint(mouse_pos):
        pygame.draw.rect(screen, HOVER_COLOR, prev_button_rect)
    else:
        pygame.draw.rect(screen, GRAY, prev_button_rect)

    if next_button_rect.collidepoint(mouse_pos):
        pygame.draw.rect(screen, HOVER_COLOR, next_button_rect)
    else:
        pygame.draw.rect(screen, GRAY, next_button_rect)

    # Vẽ chữ vào nút và căn giữa
    upload_text = button_font.render("Tải hình ảnh", True, BLACK)
    folder_text = button_font.render("Tải thư mục", True, BLACK)
    run_text = button_font.render("Chạy thuật toán", True, BLACK)
    prev_text = button_font.render("<", True, BLACK)
    next_text = button_font.render(">", True, BLACK)
    upload_text_rect = upload_text.get_rect(center=button_1_rect.center)
    folder_text_rect = folder_text.get_rect(center=button_3_rect.center)
    run_text_rect = run_text.get_rect(center=button_2_rect.center)
    prev_text_rect = prev_text.get_rect(center=prev_button_rect.center)
    next_text_rect = next_text.get_rect(center=next_button_rect.center)
    screen.blit(upload_text, upload_text_rect)
    screen.blit(folder_text, folder_text_rect)
    screen.blit(run_text, run_text_rect)
    screen.blit(prev_text, prev_text_rect)
    screen.blit(next_text, next_text_rect)

    # 4) Vẽ ô kết quả
    pygame.draw.rect(screen, BLACK, (50, 280, 500, 150), 2)

    # Tiêu đề kết quả
    result_title = font.render("Kết quả phân loại:", True, (255, 0, 0))
    screen.blit(result_title, (50, 240))

    # Vẽ label kết quả (hiển thị nhiều dòng)
    lines = classification_result.split('\n')
    y_offset = 310
    if classification_result == "Chưa có kết quả":
        no_result_surface = result_font.render("Chưa có kết quả", True, BLACK)
        no_result_rect = no_result_surface.get_rect(center=(300, 355))  # Center at x=300, y=355 (middle of result box)
        screen.blit(no_result_surface, no_result_rect)
    else:
        for line in lines:
            result_surface = result_font.render(line, True, BLACK)
            screen.blit(result_surface, (60, y_offset))
            y_offset += 30

    # Xử lý sự kiện
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if button_1_rect.collidepoint(event.pos):
                image_files = []
                selected_folder = None
                upload_image()
            elif button_2_rect.collidepoint(event.pos):
                run_algorithm()
            elif button_3_rect.collidepoint(event.pos):
                image_files = []
                uploaded_image = None
                image_name = ""
                upload_folder()
            elif prev_button_rect.collidepoint(event.pos):
                if image_files and current_image_index > 0:
                    current_image_index -= 1
                    load_image()
            elif next_button_rect.collidepoint(event.pos):
                if image_files and current_image_index < len(image_files) - 1:
                    current_image_index += 1
                    load_image()

    pygame.display.flip()  # Đảm bảo rằng màn hình được cập nhật sau mỗi vòng lặp
    pygame.time.delay(30)

pygame.quit()