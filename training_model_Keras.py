import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.layers import Dense, Dropout
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt


def train_mlp(X, y_original, learning_rates, name=""):
    print(f"\n========= HUẤN LUYỆN MLP CHO {name} =========")


    unique_labels_original = np.unique(y_original)
    label_mapping = {original_label: i for i, original_label in enumerate(unique_labels_original)}
    y_mapped = np.array([label_mapping[label] for label in y_original])
    num_classes = len(unique_labels_original)
    y_one_hot = keras.utils.to_categorical(y_mapped, num_classes)

    # Chia dữ liệu
    train_val_index, test_index = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42, stratify=y_mapped)
    X_train_val = X[train_val_index]
    y_train_val = y_mapped[train_val_index]
    y_train_val_one_hot = y_one_hot[train_val_index]

    X_test = X[test_index]
    y_test = y_mapped[test_index]
    y_test_one_hot = y_one_hot[test_index]

    train_index, val_index = train_test_split(np.arange(len(X_train_val)), test_size=0.2, random_state=42, stratify=y_train_val)
    X_train = X_train_val[train_index]
    y_train = y_train_val[train_index]
    y_train_one_hot = y_train_val_one_hot[train_index]
    
    X_val = X_train_val[val_index]
    y_val = y_train_val[val_index]
    y_val_one_hot = y_train_val_one_hot[val_index]

    histories = {}
    results = {}
    best_accuracy = -1
    best_model = None
    best_lr = None

    for lr in learning_rates:
        print(f"\n--- Huấn luyện với Learning Rate: {lr} ---")

        model = keras.Sequential([
            Dense(4096, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.2),
            Dense(2048, activation='relu'),
            Dropout(0.2),
            Dense(1024, activation='relu'),
            Dense(512, activation='relu'), 
            Dense(256, activation='relu'),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])

        optimizer = keras.optimizers.Adam(learning_rate=lr)
        model.compile(optimizer=optimizer,
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])

        early_stopping = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=50, restore_best_weights=True, mode='max')

        history = model.fit(X_train, y_train_one_hot,
                            epochs=1000,
                            batch_size=32,
                            validation_data=(X_val, y_val_one_hot),
                            callbacks=[early_stopping],
                            verbose=1)

        histories[lr] = history

        y_pred_probs = model.predict(X_test)
        y_pred = np.argmax(y_pred_probs, axis=1)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        results[lr] = {'accuracy': accuracy, 'report': report, 'model': model}

        print(f"Độ chính xác trên tập kiểm tra với LR = {lr}: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_lr = lr

    plt.figure(figsize=(12, 8))
    for lr, history in histories.items():
        plt.plot(history.history['accuracy'], label=f'Train Accuracy (LR={lr})')
        plt.plot(history.history['val_accuracy'], label=f'Val Accuracy (LR={lr})')
    plt.title(f'{name} - So sánh Accuracy giữa các Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'acc_comparison_lbp.png')
    plt.show()

    plt.figure(figsize=(12, 8))
    for lr, history in histories.items():
        plt.plot(history.history['loss'], label=f'Train Loss (LR={lr})')
        plt.plot(history.history['val_loss'], label=f'Val Loss (LR={lr})')
    plt.title(f'{name} - So sánh Loss giữa các Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'loss_comparison_lbp.png')
    plt.show()

    print("\n--- Tổng hợp độ chính xác trên tập test với từng learning rate ---")
    for lr in learning_rates:
        acc = results[lr]['accuracy']
        print(f"Learning rate: {lr:<7} --> Độ chính xác trên tập test: {acc * 100:.2f}%")

    print("\n--- Kết quả tốt nhất ---")
    print(f"Learning Rate tốt nhất: {best_lr}")
    print(f"Độ chính xác tốt nhất trên tập kiểm tra: {best_accuracy:.4f}")
    print("\nBáo cáo phân loại trên tập kiểm tra với mô hình tốt nhất:")
    print(results[best_lr]['report'])

    save_path = f"keras_best_model_{name.lower().replace(' ', '_')}.h5"
    best_model.save(save_path)
    print(f"\nMô hình tốt nhất đã được lưu vào đường dẫn: {save_path}")

learning_rates = [0.00009, 0.0001, 0.001]
# ==== Huấn luyện với HOG ====
# X_hog = np.load('TrainMLP/HOG100Label/fingerprint_features_normalized.npy', mmap_mode='r')
# y_hog = np.load('TrainMLP/HOG100Label/fingerprint_labels.npy', mmap_mode='r')

# train_mlp(X_hog, y_hog, learning_rates, name="HOG 100 labels")


# ==== Huấn luyện với LBP ====
X_lbp = np.load('TrainMLP/LBP100Label/fingerprint_features_normalized.npy', mmap_mode='r')
y_lbp = np.load('TrainMLP/LBP100Label/fingerprint_labels.npy', mmap_mode='r')
train_mlp(X_lbp, y_lbp, learning_rates, name="LBP 100 labels")
