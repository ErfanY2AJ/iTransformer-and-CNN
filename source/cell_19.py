import os
import zipfile
import cv2
import numpy as np
from matplotlib import pyplot as plt

# Path to the zip file (adjust as necessary)
zip_path =  '/content/train.zip'

# Extract the zip file
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('/content')

# Directory path for the extracted files
train_dir = '/content/train'

# Categories
categories = ['COVID', 'NORMAL']

# Function to load images and labels
def load_images_labels(base_dir, categories):
    images = []
    labels = []
    count_dict = {category: 0 for category in categories}

    for category in categories:
        class_num = categories.index(category)
        path = os.path.join(base_dir, category)
        print(f'Processing {category}...')
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                print(f'Original shape of {filename}: {img.shape}')  # Print shape before resizing
                img = cv2.resize(img, (150, 150))
                images.append(img)
                labels.append(class_num)
                count_dict[category] += 1
        print(f'Loaded {count_dict[category]} images from {category}')

    return np.array(images), np.array(labels), count_dict

# Load images and labels
train_images, train_labels, sample_counts = load_images_labels(train_dir, categories)

# Print dataset details
print('Total images:', len(train_images))
print('Total labels:', len(train_labels))
print('Data type:', train_images.dtype)
print('Shape of image data:', train_images.shape)
print('Shape of label data:', train_labels.shape)
print('Number of COVID samples:', sample_counts['COVID'])
print('Number of NORMAL samples:', sample_counts['NORMAL'])

# Show a few images
for i in range(len(train_images)):
    if train_labels[i] == categories.index('NORMAL'):
        plt.imshow(train_images[i], cmap='gray')
        plt.title('Label: NORMAL')
        plt.show()
        break

