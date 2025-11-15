import os
import shutil
from sklearn.model_selection import train_test_split


dataset_dir = os.path.join('dataset', 'PlantVillage')  
train_dir = os.path.join('dataset', 'train')
valid_dir = os.path.join('dataset', 'valid')

os.makedirs(train_dir, exist_ok=True)
os.makedirs(valid_dir, exist_ok=True)

for class_name in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, class_name)
    if os.path.isdir(class_path):
        images = os.listdir(class_path)
        train_imgs, valid_imgs = train_test_split(images, test_size=0.2, random_state=42)

        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(valid_dir, class_name), exist_ok=True)

        for img in train_imgs:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(train_dir, class_name, img))

        for img in valid_imgs:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(valid_dir, class_name, img))

print(" Dataset successfully split into 'train' and 'valid' folders!")
