import os
import zipfile
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, BatchNormalization
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from matplotlib import pyplot as plt

# Set the path for the zip file and extract it
zip_path = '/content/drive/MyDrive/machine learning - bouns peoject/train.zip'
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('/content')

train_dir = '/content/train'
categories = ['COVID', 'NORMAL']

def augment_image(img):
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)  # Horizontal flip
    # Add more augmentations if needed
    return img

def load_images_labels(base_dir, categories):
    images = []
    labels = []
    for category in categories:
        class_num = categories.index(category)
        path = os.path.join(base_dir, category)
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (224, 224))
                images.append(img)
                labels.append(class_num)
                aug_img = augment_image(img)
                images.append(aug_img)
                labels.append(class_num)
    return np.array(images), np.array(labels)

# Load images and labels
train_images, train_labels = load_images_labels(train_dir, categories)
train_images = train_images.reshape(-1, 224, 224, 1) / 255.0  # Normalize and reshape

# Define the model
model = Sequential([
    Conv2D(64, (3, 3), activation='relu', input_shape=(224, 224, 1)),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(256, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Conv2D(256, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(train_images, train_labels, epochs=50, batch_size=32)

# Predict labels
predictions = model.predict(train_images)
predicted_classes = (predictions > 0.5).astype(int).flatten()

# Print classification report
print(classification_report(train_labels, predicted_classes, target_names=categories))

# Plot confusion matrix
conf_matrix = confusion_matrix(train_labels, predicted_classes)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')
plt.show()
