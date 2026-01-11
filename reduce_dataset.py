import os
import shutil

def reduce_dataset(source_dir, dest_dir, max_images=200):
    os.makedirs(dest_dir, exist_ok=True)
    for class_folder in os.listdir(source_dir):
        src_class_path = os.path.join(source_dir, class_folder)
        dst_class_path = os.path.join(dest_dir, class_folder)
        os.makedirs(dst_class_path, exist_ok=True)

        images = os.listdir(src_class_path)[:max_images]
        for img in images:
            shutil.copy(os.path.join(src_class_path, img), os.path.join(dst_class_path, img))

# Reduce both train and test datasets
reduce_dataset("dataset/train", "dataset_reduced/train", max_images=200)
reduce_dataset("dataset/test", "dataset_reduced/test", max_images=50)
