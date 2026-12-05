import os
import zipfile
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from matplotlib import pyplot as plt

# Upload the zip file to your Google Colab session first
zip_path = '/content/drive/MyDrive/machine learning - bouns peoject/train.zip'

# Extract the zip file
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('/content')

# Set the directory path for the extracted files
train_dir = '/content/train'

# Categories
categories = ['COVID', 'NORMAL']

def rotate_image(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def augment_image(img):
    aug_images = []
    # Original image
    aug_images.append(img)
    # Flip the image horizontally
    flipped_img = cv2.flip(img, 1)  # 1 means flipping horizontally
    aug_images.append(flipped_img)
    # Rotate 90, 180, 270 degrees
    for angle in [90, 180, 270]:
        aug_images.append(rotate_image(img, angle))
        aug_images.append(rotate_image(flipped_img, angle))  # Also apply rotation to the flipped image
    return aug_images

# Function to load images and labels
def load_images_labels(base_dir, categories):
    images = []
    labels = []
    for category in categories:
        class_num = categories.index(category)
        path = os.path.join(base_dir, category)
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            img = cv2.imread(file_path, cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.resize(img, (150, 150))
                augmented_imgs = augment_image(img)
                for aug_img in augmented_imgs:
                    images.append(aug_img)
                    labels.append(class_num)

    return np.array(images), np.array(labels)

# Load images and labels
train_images, train_labels = load_images_labels(train_dir, categories)
# print("Shape of train_images before reshaping:", train_images.shape)
train_images = train_images.reshape(-1, 150, 150, 3) / 255.0  # Normalize and reshape the images


# Define the CNN model
model = Sequential([
    Conv2D(64, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    BatchNormalization(axis=-1),
    MaxPooling2D((2, 2)),  # 2x2 Max pooling
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(axis=-1),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(axis=-1) ,
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(axis=-1) ,
    MaxPooling2D((2, 2)),
    Conv2D(256, (3, 3), activation='relu'),
     BatchNormalization(axis=-1) ,
    MaxPooling2D((2, 2)),
    Conv2D(256, (3, 3), activation='relu'),
    BatchNormalization(axis=-1) ,
    MaxPooling2D((2, 2)),
    BatchNormalization(axis=-1) ,
    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(axis=-1) ,
    Dense(256, activation='relu'),
    BatchNormalization(axis=-1) ,
    Dense(1, activation='sigmoid')

])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# # Train the model
model.fit(train_images, train_labels, epochs=50, batch_size=32)

# Predict labels
predictions = model.predict(train_images)
predicted_classes = (predictions > 0.5).astype(int).flatten()


true_classes = train_labels.flatten()

# print("True classes:", true_classes)
# print("Type of true_classes:", type(true_classes))
# print("true_classes shape:", true_classes.shape)
# print("predicted_classes shape:", predicted_classes.shape)

# Print classification report
print(classification_report(true_classes, predicted_classes, target_names=categories))

# Plot confusion matrix
conf_matrix = confusion_matrix(true_classes, predicted_classes)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')
plt.show()



