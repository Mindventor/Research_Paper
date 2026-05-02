import os
import shutil
import pandas as pd
import torch
from torchvision.utils import save_image
from models import create_model
from data import create_dataset
import itertools

# --- CONFIGURATION ---
base_path = '/Users/mindventor/Desktop/archive'
csv_path = os.path.join(base_path, 'cleaned_fold_data.csv')
checkpoints_dir = os.path.join(base_path, 'pytorch-CycleGAN-and-pix2pix', 'checkpoints')

# Number of synthetic images to generate per class
num_images_per_class = {
    'benign': 2627,
    'malignant': 2627,
}

# --- SHARED OPTIONS ---
def make_opts(label):
    class Args:
        dataroot = os.path.join(base_path, f'cyclegan_dataset_{label}')
        name = f'cyclegan_{label}'
        model = 'test'
        phase = 'test'
        no_dropout = True
        no_flip = True
        load_size = 224
        crop_size = 224
        dataset_mode = 'unaligned'
        direction = 'AtoB'
        epoch = 'latest'
        serial_batches = True
        num_test = 1000
        gpu_ids = []
        preprocess = 'resize_and_crop'
        model_suffix = '_A'
        input_nc = 3
        output_nc = 3
        ngf = 64
        netG = 'resnet_9blocks'
        norm = 'instance'
        init_type = 'normal'
        init_gain = 0.02
        verbose = False
        batch_size = 1
        input_dir = ''
        results_dir = './results/'
        aspect_ratio = 1.0
        display_id = -1
        load_iter = 0
        max_dataset_size = float("inf")
        num_threads = 0

    Args.checkpoints_dir = checkpoints_dir
    opt = Args()
    opt.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    opt.isTrain = False
    opt.phase = 'train'
    return opt

# --- GENERATE SYNTHETIC IMAGES FOR ONE CLASS ---
def generate_synthetic_images(label, num_images):
    output_dir = os.path.join(base_path, f'synthetic_{label}')
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    opt = make_opts(label)
    model = create_model(opt)
    model.setup(opt)
    dataset = create_dataset(opt)

    new_entries = []
    for i, data in enumerate(itertools.cycle(dataset)):
        if i >= num_images:
            break
        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()

        fake = visuals.get('fake_B') or visuals.get('fake_A') or visuals.get('fake')
        if fake is None or not torch.is_tensor(fake):
            print(f"[{label}][{i}] No valid fake tensor found, skipping...")
            continue

        try:
            filename = f'synthetic_{label}_{i}.png'
            save_path = os.path.join(output_dir, filename)
            save_image(fake, save_path, normalize=True)
            print(f"[{label}][{i}] Saved: {filename}")
            new_entries.append({
                'fold': 0,
                'mag': '40X',
                'grp': 'synthetic',
                'filename': filename,
                'label': label
            })
        except Exception as e:
            print(f"[{label}][{i}] Error saving image: {e}")
            continue

    return new_entries

# --- UPDATE CSV ---
def update_csv(csv_path, all_entries):
    df = pd.read_csv(csv_path)
    new_df = pd.DataFrame(all_entries)
    updated_df = pd.concat([df, new_df], ignore_index=True)
    updated_df.to_csv(csv_path, index=False)

# --- RUN PIPELINE FOR BOTH CLASSES ---
all_entries = []
for label, num_images in num_images_per_class.items():
    print(f"\n--- Generating {num_images} synthetic {label} images ---")
    entries = generate_synthetic_images(label, num_images)
    all_entries.extend(entries)
    print(f"Generated {len(entries)} synthetic {label} images.")

update_csv(csv_path, all_entries)

print(f"\nTotal synthetic images generated: {len(all_entries)}")
for label in num_images_per_class:
    count = sum(1 for e in all_entries if e['label'] == label)
    print(f"  {label}: {count}")
print("Sample entries:")
print(pd.DataFrame(all_entries).head())