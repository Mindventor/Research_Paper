import os
import shutil
from glob import glob

base_path = '/Users/mindventor/Desktop/archive'
breast_dir = os.path.join(base_path, 'BreaKHis_v1/histology_slides/breast')

# Prepare datasets for both benign and malignant
for label in ['benign', 'malignant']:
    source_dir = os.path.join(breast_dir, label)
    dataset_dir = os.path.join(base_path, f'cyclegan_dataset_{label}')
    trainA_dir = os.path.join(dataset_dir, 'trainA')
    trainB_dir = os.path.join(dataset_dir, 'trainB')
    os.makedirs(trainA_dir, exist_ok=True)
    os.makedirs(trainB_dir, exist_ok=True)

    image_paths = glob(os.path.join(source_dir, '**', '*.png'), recursive=True)

    for i, img_path in enumerate(image_paths):
        filename = f'{label}_{i}.png'
        shutil.copy(img_path, os.path.join(trainA_dir, filename))
        shutil.copy(img_path, os.path.join(trainB_dir, filename))

    print(f"Copied {len(image_paths)} {label} images to {dataset_dir}")