import shutil
from pathlib import Path

#Train với bộ dữ liệu nhỏ cho nhanh

# Đường dẫn đến thư mục chứa ảnh gốc - đã cắt viền
original_dir = Path('SOCOFing/Real/CroppedImage')
# original_dir = Path('SOCOFing/Altered/Altered-Easy')
# original_dir = Path('SOCOFing/Altered/Altered-Medium')
# original_dir = Path('SOCOFing/Altered/Altered-Hard')

# Đường dẫn đến thư mục đích chứa các thư mục nhãn
output_root_dir = Path('TrainMLP/100LabelImageDataset')
# output_root_dir = Path('Test/Test100/Easy')
# output_root_dir = Path('Test/Test100/Medium')
# output_root_dir = Path('Test/Test100/Hard')
output_root_dir.mkdir(parents=True, exist_ok=True)

# Số lượng nhãn và số lượng ảnh trên mỗi nhãn bạn muốn tạo
num_labels = 100 #max label là 600 nhưng máy em chạy không nổi   
images_per_label = 10

# Sắp xếp các file theo nhãn
def get_label_from_filename(filename):
    parts = filename.split('__')
    if len(parts) > 0:
        try:
            return int(parts[0])
        except ValueError:
            return float('inf') # Đặt các file không hợp lệ xuống cuối
    return float('inf')

all_files = sorted(original_dir.glob('*.BMP'), key=lambda path: get_label_from_filename(path.stem))

# Tập hợp các ID nhãn đã được tạo
created_labels = set()

# Đếm số lượng ảnh đã được sao chép cho mỗi nhãn
label_counts = {}

# Duyệt qua các file đã sắp xếp
for file_path in all_files:
    file_name = file_path.stem
    parts = file_name.split('__')
    if len(parts) > 0:
        try:
            label_id = int(parts[0])
            label_str = str(label_id)

            # Chỉ xử lý nếu số lượng nhãn chưa đạt đến mục tiêu
            if len(created_labels) < num_labels:
                # Tạo thư mục nhãn nếu chưa tồn tại
                label_dir = output_root_dir / label_str
                label_dir.mkdir(parents=True, exist_ok=True)

                # Nếu nhãn này chưa được tạo hoặc số lượng ảnh cho nhãn này chưa đủ
                if label_str not in label_counts or label_counts[label_str] < images_per_label:
                    # Sao chép ảnh vào thư mục nhãn
                    destination_path = label_dir / file_path.name
                    shutil.copy(file_path, destination_path)
                    print(f"Đã sao chép '{file_path.name}' vào '{label_dir}'")

                    # Cập nhật số lượng ảnh cho nhãn
                    label_counts[label_str] = label_counts.get(label_str, 0) + 1

                    # Theo dõi các nhãn đã được tạo đủ số lượng ảnh
                    if label_str not in created_labels and label_counts[label_str] == images_per_label:
                        created_labels.add(label_str)
                        print(f"Đã thu thập đủ {images_per_label} ảnh cho nhãn '{label_str}'")

            # Dừng vòng lặp nếu đã tạo đủ số lượng nhãn
            if len(created_labels) == num_labels and all(count == images_per_label for count in label_counts.values()):
                print(f"\nĐã tạo {num_labels} thư mục nhãn, mỗi thư mục chứa {images_per_label} ảnh.")
                break

        except ValueError:
            print(f"Không thể trích xuất ID từ tên file: {file_name}")

print("Hoàn thành việc tổ chức ảnh.")