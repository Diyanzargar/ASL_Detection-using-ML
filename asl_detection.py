"""ASL Detection using Deep Learning"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import warnings

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)


def check_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    print(f"TensorFlow {tf.__version__}, GPU: {'Yes' if gpus else 'No'}")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def load_data():
    train_dir = 'archive/asl_alphabet_train/asl_alphabet_train'
    test_dir = 'archive/asl_alphabet_test/asl_alphabet_test'

    if not os.path.exists(train_dir):
        print(f"Dataset not found: {train_dir}")
        return None, None, None

    class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    print(f"Classes: {len(class_names)}")

    # Sample images
    fig, axes = plt.subplots(4, 7, figsize=(14, 8))
    for i, (ax, cls) in enumerate(zip(axes.ravel(), class_names[:28])):
        img_path = os.path.join(train_dir, cls, os.listdir(os.path.join(train_dir, cls))[0])
        ax.imshow(Image.open(img_path))
        ax.set_title(cls)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('outputs/sample_images.png', dpi=150)
    plt.close()

    return train_dir, test_dir, class_names


def create_generators(train_dir, class_names, img_size=64, batch_size=32):
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        validation_split=0.2
    )

    val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=(img_size, img_size), batch_size=batch_size,
        class_mode='categorical', subset='training', shuffle=True
    )

    val_gen = val_datagen.flow_from_directory(
        train_dir, target_size=(img_size, img_size), batch_size=batch_size,
        class_mode='categorical', subset='validation', shuffle=False
    )

    joblib.dump(train_gen.class_indices, 'models/class_indices.joblib')

    return train_gen, val_gen, img_size, len(class_names)


def build_cnn(img_size, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, 3, padding='same', activation='relu', input_shape=(img_size, img_size, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Conv2D(256, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print(f"Model params: {model.count_params():,}")
    return model


def build_transfer_model(img_size, num_classes):
    base = applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_size, img_size, 3))
    base.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model, base


def train(model, train_gen, val_gen, epochs=20):
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
        ModelCheckpoint('models/best_model.keras', monitor='val_accuracy', save_best_only=True)
    ]

    history = model.fit(train_gen, epochs=epochs, validation_data=val_gen, callbacks=callbacks)

    # Plot history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Val')
    axes[0].set_title('Accuracy')
    axes[0].legend()

    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Val')
    axes[1].set_title('Loss')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('outputs/training_history.png', dpi=150)
    plt.close()

    return history


def evaluate(model, val_gen, class_names):
    val_loss, val_acc = model.evaluate(val_gen)
    print(f"Validation: Accuracy={val_acc:.4f}, Loss={val_loss:.4f}")

    val_gen.reset()
    y_pred = np.argmax(model.predict(val_gen), axis=1)
    y_true = val_gen.classes

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', ax=ax)
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=150)
    plt.close()

    # Per-class accuracy
    per_class = cm.diagonal() / cm.sum(axis=1)
    acc_df = pd.DataFrame({'class': class_names, 'accuracy': per_class}).sort_values('accuracy')

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.barplot(data=acc_df, x='accuracy', y='class', ax=ax)
    ax.set_title('Per-class Accuracy')
    plt.tight_layout()
    plt.savefig('outputs/per_class_accuracy.png', dpi=150)
    plt.close()

    return val_acc


def test_images(model, test_dir, img_size, class_names):
    if not os.path.exists(test_dir):
        return

    images, labels = [], []
    for f in os.listdir(test_dir):
        if f.endswith('.jpg'):
            img = Image.open(os.path.join(test_dir, f)).resize((img_size, img_size))
            images.append(np.array(img) / 255.0)
            labels.append(f.split('_')[0])

    if not images:
        return

    images = np.array(images)
    preds = np.argmax(model.predict(images), axis=1)
    pred_labels = [class_names[i] for i in preds]

    correct = sum(l == p for l, p in zip(labels, pred_labels))
    print(f"Test accuracy: {correct}/{len(labels)}")


def save_model(model, img_size, class_names):
    model.save('models/best_model.keras')
    joblib.dump({'img_size': img_size, 'class_names': class_names}, 'models/model_info.joblib')
    print("Model saved: models/best_model.keras")


def load_saved_model():
    info = joblib.load('models/model_info.joblib')
    model = keras.models.load_model('models/best_model.keras')
    return model, info


def predict_from_image(image_path):
    model, info = load_saved_model()
    img = Image.open(image_path).resize((info['img_size'], info['img_size']))
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

    preds = model.predict(img_array, verbose=0)[0]
    top_idx = np.argsort(preds)[-5:][::-1]

    print(f"Prediction: {info['class_names'][top_idx[0]]} ({preds[top_idx[0]]:.1%})")
    for i in top_idx:
        print(f"  {info['class_names'][i]}: {preds[i]:.1%}")

    return info['class_names'][top_idx[0]]


def predict_realtime():
    if not CV2_AVAILABLE:
        print("OpenCV not installed")
        return

    model, info = load_saved_model()
    cap = cv2.VideoCapture(0)

    print("Webcam started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        roi = frame[10:210, -210:-10]

        img = cv2.resize(roi, (info['img_size'], info['img_size']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
        pred = model.predict(np.expand_dims(img, 0), verbose=0)[0]
        label = info['class_names'][np.argmax(pred)]

        cv2.rectangle(frame, (-210, 10), (-10, 210), (0, 255, 0), 2)
        cv2.putText(frame, f"{label}: {pred.max():.1%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('ASL Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main(use_transfer=False, epochs=20, img_size=64, batch_size=32):
    print("=" * 50)
    print("ASL DETECTION")
    print("=" * 50)

    check_gpu()

    result = load_data()
    if result[0] is None:
        return
    train_dir, test_dir, class_names = result

    train_gen, val_gen, img_size, num_classes = create_generators(train_dir, class_names, img_size, batch_size)

    if use_transfer:
        model, base = build_transfer_model(img_size, num_classes)
    else:
        model = build_cnn(img_size, num_classes)

    train(model, train_gen, val_gen, epochs)
    val_acc = evaluate(model, val_gen, list(train_gen.class_indices.keys()))
    test_images(model, test_dir, img_size, list(train_gen.class_indices.keys()))
    save_model(model, img_size, list(train_gen.class_indices.keys()))

    print("\nDone! Check outputs/ for visualizations.")


if __name__ == "__main__":
    main(use_transfer=False, epochs=20)
