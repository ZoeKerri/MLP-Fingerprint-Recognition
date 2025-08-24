from PIL import Image
import os

def crop_img(img_path, save_path, crop_left, crop_top, crop_right, crop_bottom):
    try:
        anh = Image.open(img_path)
        width, height = anh.size

        if crop_left > 0 or crop_top > 0 or crop_right > 0 or crop_bottom > 0:
            new_width = width - crop_left - crop_right
            new_height = height - crop_top - crop_bottom

            if new_width <= 0 or new_height <= 0:
                print(f"Kích thước sau khi cắt không hợp lệ cho ảnh: {img_path}")
                return

            vung_cat = (crop_left, crop_top, width - crop_right, height - crop_bottom)
            anh_da_cat = anh.crop(vung_cat)
            anh_da_cat.save(save_path)
            print(f"Đã cắt {crop_left}px trái, {crop_top}px trên, {crop_right}px phải, {crop_bottom}px dưới, lưu tại: {save_path}")
        else:
            print(f"Không có pixel nào được cắt cho ảnh: {img_path}")
            anh.save(save_path) 

    except FileNotFoundError:
        print(f"Không tìm thấy ảnh: {img_path}")
    except Exception as e:
        print(f"Lỗi khi xử lý ảnh {img_path}: {e}")

# Đường dẫn đến thư mục chứa ảnh gốc
original_picture_folder = "SOCOFing/Real"

# Đường dẫn đến thư mục sẽ chứa ảnh đã cắt
cut_picture_folder = "SOCOFing/CroppedImage"

# Số pixel cần cắt
pixel_crop_left = 2
pixel_crop_top = 2
pixel_crop_right = 4
pixel_crop_bottom = 4

# Tạo thư mục đích nếu nó chưa tồn tại
os.makedirs(cut_picture_folder, exist_ok=True)

# Lặp qua tất cả các file trong thư mục gốc
for ten_file in os.listdir(original_picture_folder):
    if ten_file.lower().endswith(".bmp"):
        duong_dan_input = os.path.join(original_picture_folder, ten_file)
        duong_dan_output = os.path.join(cut_picture_folder, ten_file)
        crop_img(duong_dan_input, duong_dan_output, pixel_crop_left, pixel_crop_top, pixel_crop_right, pixel_crop_bottom)

print("Hoàn tất quá trình cắt ảnh.")