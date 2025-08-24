import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import rotate, shift
from skimage.feature import local_binary_pattern
from sklearn.preprocessing import StandardScaler
import joblib

def rotate_image(image, angle):
    return rotate(image, angle, reshape=False, mode='nearest')

def shift_image(image, shift_x, shift_y):
    return shift(image, (shift_y, shift_x), mode='nearest')

def zoom_image(image, zoom_factor):
    h, w = image.shape
    new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)

    if zoom_factor > 1:
        zoomed = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        start_h = (zoomed.shape[0] - h) // 2
        start_w = (zoomed.shape[1] - w) // 2
        return zoomed[start_h:start_h + h, start_w:start_w + w]
    else:
        zoomed = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        result = np.zeros((h, w), dtype=image.dtype)
        start_h = (h - new_h) // 2
        start_w = (w - new_w) // 2
        result[start_h:start_h + new_h, start_w:start_w + new_w] = zoomed
        return result

def extract_lbp_features(img_gray, P=8, R=1):
    lbp = local_binary_pattern(img_gray, P, R, method='default')
    (hist, _) = np.histogram(lbp.ravel(),
                             bins=256,        
                             range=(0, 256))   #tạo vector histogram cho 256 giá trị của kênh màu
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)  # Normalize histogram
    return hist

def process_image(img, label, features_data, labels):
    resized_img = cv2.resize(img, (90, 97))
    features_data.append(extract_lbp_features(resized_img))
    labels.append(label)

    for shift_x in [-20, -10, 10, 20]:
        shifted_img = shift_image(img, shift_x, 0)
        shifted_resized = cv2.resize(shifted_img, (90, 97))
        features_data.append(extract_lbp_features(shifted_resized))
        labels.append(label)

    for angle in range(-90, 91, 15):
        if angle != 0:
            rotated_img = rotate_image(img, angle)
            rotated_resized = cv2.resize(rotated_img, (90, 97))
            features_data.append(extract_lbp_features(rotated_resized))
            labels.append(label)

    for factor in [0.8, 0.9, 1.1, 1.2, 1.3]:
        zoomed_img = zoom_image(img, factor)
        zoomed_resized = cv2.resize(zoomed_img, (90, 97))
        features_data.append(extract_lbp_features(zoomed_resized))
        labels.append(label)


def main():
    original_images_dir = Path('TrainMLP/100LabelImageDataset/')
    features_data = []
    labels = []

    for label_dir in filter(lambda d: d.is_dir(), original_images_dir.iterdir()):
        label = int(label_dir.name)
        for image_path in label_dir.glob('*.BMP'):
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                process_image(img, label, features_data, labels)

    # Chuyển về mảng numpy
    X = np.array(features_data)
    y = np.array(labels)

    # Chuẩn hóa
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Lưu kết quả
    output_dir = Path('TrainMLP/LBP100Label')
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / 'fingerprint_features_normalized.npy', X_scaled)
    np.save(output_dir / 'fingerprint_labels.npy', y)
    joblib.dump(scaler, output_dir / 'scaler.pkl')

if __name__ == '__main__':
    main()
