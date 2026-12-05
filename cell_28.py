
import os
import zipfile
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from matplotlib import pyplot as plt

# Path to the uploaded test dataset zip file
zip_path = '/content/drive/MyDrive/machine learning - bouns peoject/test.zip'

# Directory where the extracted files will be stored
extract_dir = '/content/test/test/test/test'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

# Define the directory path for the extracted files
test_dir = os.path.join(extract_dir, 'test')

# Categories (ensure these are the same as used during training)
categories = ['COVID', 'NORMAL']

# Function to load and preprocess images
def load_images_labels(base_dir, categories):
    images = []
    labels = []
    for category in categories:
        class_num = categories.index(category)
        path = os.path.join(base_dir, category)
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            img = cv2.imread(file_path, cv2.IMREAD_COLOR)  # Load in RGB color mode
            if img is not None:
                img = cv2.resize(img, (150, 150))  # Resize to match the model's input size
                img = img.astype(np.float32) / 255.0  # Normalize pixel values to [0, 1]
                images.append(img)
                labels.append(class_num)
    return np.array(images), np.array(labels)

# Load and preprocess the test data
test_images, test_labels = load_images_labels(test_dir, categories)

# Predict the labels for the test data
predictions = model.predict(test_images)
predicted_classes = (predictions > 0.5).astype(int).flatten()  # Convert probabilities to binary labels

# Assuming test_labels are already in the correct format (0 or 1) and not one-hot encoded
true_classes = test_labels.flatten()

# Print classification report
clsrpt = classification_report(true_classes, predicted_classes, target_names=categories)
print(clsrpt)

# Plot confusion matrix
conf_matrix = confusion_matrix(true_classes, predicted_classes)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix')
plt.ylabel('Actual Classes')
plt.xlabel('Predicted Classes')
plt.show()
