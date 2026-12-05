import os
import zipfile
import cv2
import numpy as np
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

def augment_image(img):
    # Randomly flip the image horizontally
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)  # 1 means flipping horizontally
    return img

# Function to load images and labels
def load_images_labels(base_dir, categories):
    images = []
    labels = []
    count_dict = {category: 0 for category in categories}  # Dictionary to count samples for each category

    for category in categories:
        class_num = categories.index(category)
        path = os.path.join(base_dir, category)
        print(f'Processing {category}...')
        for filename in os.listdir(path):
            file_path = os.path.join(path, filename)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale
            if img is not None:
                img = cv2.resize(img, (224, 224))
                images.append(img)
                labels.append(class_num)
                count_dict[category] += 1

                # Augment the image
                aug_img = augment_image(img)
                images.append(aug_img)
                labels.append(class_num)

        print(f'Loaded {count_dict[category]} original images and augmented from {category}')

    return np.array(images), np.array(labels), count_dict

# Load images and labels
train_images, train_labels, sample_counts = load_images_labels(train_dir, categories)

# Print the dataset's details
print('Total images:', len(train_images))
print('Total labels:', len(train_labels))
print('Data type:', train_images.dtype)
print('Shape of image data:', train_images.shape)
print('Shape of label data:', train_labels.shape)
print('Number of COVID samples:', sample_counts['COVID'])
print('Number of NORMAL samples:', sample_counts['NORMAL'])

# Show a few images
for i in range(10):  # Show first 10 images
    plt.imshow(train_images[i], cmap='gray')
    plt.title('Label: ' + categories[train_labels[i]])
    plt.show()
