import os
import zipfile
import cv2
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

# Path to the uploaded test dataset zip file
zip_path = '/content/drive/MyDrive/machine learning - bouns peoject/test.zip'

# Directory where the extracted files will be stored
extract_dir = '/content/test/test/test/test'

# Extract the zip file
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

# Function to load and preprocess images
def load_and_preprocess_images(base_dir, categories):
    data = {}
    for category in categories:
        class_path = os.path.join(base_dir, category)
        images = []
        filenames = os.listdir(class_path)
        for filename in filenames:
            img_path = os.path.join(class_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img is not None:
                img = cv2.resize(img, (150, 150))
                img = img.astype(np.float32) / 255.0
                images.append(img)
        data[category] = np.array(images)
    return data

# Categories in the dataset
categories = ['COVID', 'NORMAL']

# Load and preprocess images for each category
test_data = load_and_preprocess_images(extract_dir, categories)

# Print the details of the loaded data
for category, images in test_data.items():
    print(f"Category: {category}")
    print(f"Data type: {images.dtype}")
    print(f"Shape: {images.shape}")
