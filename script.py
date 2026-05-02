import subprocess
import sys
import os

base_path = '/Users/mindventor/Desktop/archive'
script_dir = os.path.dirname(os.path.abspath(__file__))

for label in ['benign', 'malignant']:
    print(f"Starting CycleGAN training for {label}...")
    cmd = [
        sys.executable, os.path.join(script_dir, 'train.py'),
        '--dataroot', f'{base_path}/cyclegan_dataset_{label}',
        '--name', f'cyclegan_{label}',
        '--model', 'cycle_gan',
        '--direction', 'AtoB',
        '--dataset_mode', 'unaligned',
        '--preprocess', 'resize_and_crop',
        '--load_size', '224',
        '--crop_size', '224',
        '--input_nc', '3',
        '--output_nc', '3',
        '--gpu_ids', '-1',
        '--display_id', '-1',
        '--n_epochs', '5',
        '--n_epochs_decay', '5'
    ]
    result = subprocess.run(cmd, cwd=script_dir)
    if result.returncode != 0:
        print(f"Training for {label} failed with exit code {result.returncode}")
        sys.exit(1)
    print(f"CycleGAN training for {label} completed.")