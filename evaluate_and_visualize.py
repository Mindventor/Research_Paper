"""
CycleGAN Evaluation & Visualization Script
===========================================
Evaluates the CycleGAN using multiple metrics and visualizes
both benign and malignant synthetic images.

Metrics computed:
  - Pixel-level : SSIM, PSNR, MSE (on cycle-reconstructed images)
  - Feature-level: FID (real vs. fake distributions via InceptionV3)
  - Discriminator: Average D scores on real vs. fake images

Outputs:
  - Console metrics summary table
  - Saved visualization grids in gan_evaluation_results/
"""

import os
import sys
import math
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
from torchvision import transforms, models
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from collections import OrderedDict
from scipy import linalg

# ─── Add project root to path ───────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import create_model
from data import create_dataset
from models import networks

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
BASE_PATH = '/Users/mindventor/Desktop/archive'
CHECKPOINTS_DIR = os.path.join(BASE_PATH, 'pytorch-CycleGAN-and-pix2pix', 'checkpoints')
OUTPUT_DIR = os.path.join(BASE_PATH, 'pytorch-CycleGAN-and-pix2pix', 'gan_evaluation_results')
NUM_EVAL_SAMPLES = 200       # Number of images to evaluate metrics on
NUM_VIS_SAMPLES = 5          # Number of images to show per visualization grid
FID_BATCH_SIZE = 50          # Batch size for FID feature extraction

# Labels to evaluate — each gets its own dataset and checkpoint
LABELS = ['benign', 'malignant']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL OPTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def make_eval_options(label):
    """Create options for a specific class label's CycleGAN model."""
    class EvalOptions:
        dataroot = os.path.join(BASE_PATH, f'cyclegan_dataset_{label}')
        name = f'cyclegan_{label}'
        model = 'cycle_gan'
        phase = 'train'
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
        checkpoints_dir = CHECKPOINTS_DIR
        preprocess = 'resize_and_crop'
        model_suffix = ''
        input_nc = 3
        output_nc = 3
        ngf = 64
        ndf = 64
        netG = 'resnet_9blocks'
        netD = 'basic'
        n_layers_D = 3
        norm = 'instance'
        init_type = 'normal'
        init_gain = 0.02
        verbose = False
        batch_size = 1
        results_dir = './results/'
        aspect_ratio = 1.0
        display_id = -1
        load_iter = 0
        max_dataset_size = float("inf")
        num_threads = 0
    return EvalOptions()


# ═══════════════════════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def tensor_to_numpy(t):
    """Convert a [-1, 1] tensor to [0, 1] numpy array (H, W, C)."""
    img = (t.cpu().squeeze(0).permute(1, 2, 0).numpy() + 1.0) / 2.0
    return np.clip(img, 0.0, 1.0)


def compute_ssim(img1, img2, window_size=11, C1=0.01**2, C2=0.03**2):
    """Compute SSIM between two numpy images in [0, 1] range."""
    from scipy.ndimage import uniform_filter
    mu1 = uniform_filter(img1, size=window_size)
    mu2 = uniform_filter(img2, size=window_size)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = uniform_filter(img1 ** 2, size=window_size) - mu1_sq
    sigma2_sq = uniform_filter(img2 ** 2, size=window_size) - mu2_sq
    sigma12 = uniform_filter(img1 * img2, size=window_size) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(np.mean(ssim_map))


def compute_psnr(img1, img2):
    """Compute PSNR between two numpy images in [0, 1] range."""
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return float(10 * math.log10(1.0 / mse))


def compute_mse(img1, img2):
    """Compute MSE between two numpy images in [0, 1] range."""
    return float(np.mean((img1 - img2) ** 2))


# ═══════════════════════════════════════════════════════════════════════════════
# FID COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════

class InceptionFeatureExtractor:
    """Extract features using InceptionV3 for FID computation."""

    def __init__(self, device):
        self.device = device
        self.model = models.inception_v3(pretrained=True, transform_input=False)
        self.model.fc = torch.nn.Identity()  # Remove classification head
        self.model.eval()
        self.model.to(device)
        self.resize = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract_features(self, images_list):
        """Extract InceptionV3 features from a list of tensors in [-1, 1]."""
        all_features = []
        for img_tensor in images_list:
            # Convert from [-1, 1] to [0, 1]
            img = (img_tensor.cpu() + 1.0) / 2.0
            img = self.resize(img.squeeze(0)).unsqueeze(0).to(self.device)
            feat = self.model(img)
            all_features.append(feat.cpu().numpy().flatten())
        return np.array(all_features)


def compute_fid(real_features, fake_features):
    """Compute FID between two sets of InceptionV3 features."""
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)

    diff = mu_real - mu_fake
    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2 * covmean)
    return float(fid)


# ═══════════════════════════════════════════════════════════════════════════════
# DISCRIMINATOR SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def load_discriminators(opt, device):
    """Manually load discriminator networks and their weights."""
    netD_A = networks.define_D(opt.output_nc, opt.ndf, opt.netD,
                               opt.n_layers_D, opt.norm,
                               opt.init_type, opt.init_gain, opt.gpu_ids)
    netD_B = networks.define_D(opt.input_nc, opt.ndf, opt.netD,
                               opt.n_layers_D, opt.norm,
                               opt.init_type, opt.init_gain, opt.gpu_ids)

    save_dir = os.path.join(opt.checkpoints_dir, opt.name)

    # Load D_A weights
    d_a_path = os.path.join(save_dir, f'{opt.epoch}_net_D_A.pth')
    if os.path.exists(d_a_path):
        state_dict = torch.load(d_a_path, map_location=str(device))
        netD_A.load_state_dict(state_dict)
        print(f'✅ Loaded D_A from {d_a_path}')
    else:
        print(f'⚠️  D_A weights not found at {d_a_path}')

    # Load D_B weights
    d_b_path = os.path.join(save_dir, f'{opt.epoch}_net_D_B.pth')
    if os.path.exists(d_b_path):
        state_dict = torch.load(d_b_path, map_location=str(device))
        netD_B.load_state_dict(state_dict)
        print(f'✅ Loaded D_B from {d_b_path}')
    else:
        print(f'⚠️  D_B weights not found at {d_b_path}')

    netD_A.eval()
    netD_B.eval()
    netD_A.to(device)
    netD_B.to(device)
    return netD_A, netD_B


@torch.no_grad()
def compute_discriminator_scores(netD, real_images, fake_images):
    """Compute average discriminator output on real vs fake images."""
    real_scores = []
    fake_scores = []
    for r in real_images:
        score = netD(r).mean().item()
        real_scores.append(score)
    for f in fake_images:
        score = netD(f).mean().item()
        fake_scores.append(score)
    return np.mean(real_scores), np.mean(fake_scores)


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def denorm(t):
    """Denormalize tensor from [-1, 1] to [0, 1]."""
    return (t.cpu().squeeze(0) + 1.0) / 2.0


def save_translation_grid(samples, title, filename, direction_label):
    """
    Save a grid showing real → fake → reconstructed.
    samples: list of dicts with keys 'real', 'fake', 'rec'
    """
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)

    col_titles = [f'Real ({direction_label.split("->")[0].strip()})',
                  f'Fake ({direction_label.split("->")[1].strip()})',
                  'Reconstructed']

    for col, ct in enumerate(col_titles):
        axes[0, col].set_title(ct, fontsize=13, fontweight='bold')

    for i, s in enumerate(samples):
        for j, key in enumerate(['real', 'fake', 'rec']):
            img = denorm(s[key]).permute(1, 2, 0).numpy()
            img = np.clip(img, 0, 1)
            axes[i, j].imshow(img)
            axes[i, j].axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'📊 Saved: {save_path}')


def save_comparison_grid(benign_samples, malignant_samples, filename):
    """Save a side-by-side comparison of real vs synthetic for both classes."""
    n = min(len(benign_samples), len(malignant_samples), 4)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    fig.suptitle('Real vs Synthetic Comparison: Benign & Malignant',
                 fontsize=16, fontweight='bold', y=1.02)

    col_titles = ['Real (Domain A)', 'Synthetic Benign (fake_B)',
                  'Real (Domain B)', 'Synthetic Malignant (fake_A)']
    for col, ct in enumerate(col_titles):
        axes[0, col].set_title(ct, fontsize=11, fontweight='bold')

    for i in range(n):
        # Benign: real_A → fake_B
        real_a = denorm(benign_samples[i]['real']).permute(1, 2, 0).numpy()
        fake_b = denorm(benign_samples[i]['fake']).permute(1, 2, 0).numpy()
        axes[i, 0].imshow(np.clip(real_a, 0, 1))
        axes[i, 0].axis('off')
        axes[i, 1].imshow(np.clip(fake_b, 0, 1))
        axes[i, 1].axis('off')

        # Malignant: real_B → fake_A
        real_b = denorm(malignant_samples[i]['real']).permute(1, 2, 0).numpy()
        fake_a = denorm(malignant_samples[i]['fake']).permute(1, 2, 0).numpy()
        axes[i, 2].imshow(np.clip(real_b, 0, 1))
        axes[i, 2].axis('off')
        axes[i, 3].imshow(np.clip(fake_a, 0, 1))
        axes[i, 3].axis('off')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'📊 Saved: {save_path}')


def save_metrics_chart(metrics, filename):
    """Save a bar chart summary of all metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('CycleGAN Evaluation Metrics Summary',
                 fontsize=16, fontweight='bold')

    # --- Pixel-level metrics ---
    pixel_labels = ['SSIM\n(A↔recA)', 'SSIM\n(B↔recB)',
                    'PSNR\n(A↔recA)', 'PSNR\n(B↔recB)']
    pixel_values = [metrics['ssim_A'], metrics['ssim_B'],
                    metrics['psnr_A'], metrics['psnr_B']]
    colors = ['#2196F3', '#4CAF50', '#2196F3', '#4CAF50']
    bars = axes[0].bar(pixel_labels, pixel_values, color=colors, edgecolor='white')
    axes[0].set_title('Pixel-Level Quality', fontweight='bold')
    axes[0].set_ylabel('Score')
    for bar, val in zip(bars, pixel_values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9)

    # --- MSE ---
    mse_labels = ['MSE (A↔recA)', 'MSE (B↔recB)']
    mse_values = [metrics['mse_A'], metrics['mse_B']]
    bars = axes[1].bar(mse_labels, mse_values, color=['#FF9800', '#F44336'],
                       edgecolor='white')
    axes[1].set_title('Reconstruction Error (MSE)', fontweight='bold')
    axes[1].set_ylabel('MSE')
    for bar, val in zip(bars, mse_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{val:.6f}', ha='center', va='bottom', fontsize=9)

    # --- Discriminator scores ---
    disc_labels = ['D_A\n(real_B)', 'D_A\n(fake_B)', 'D_B\n(real_A)', 'D_B\n(fake_A)']
    disc_values = [metrics.get('d_a_real', 0), metrics.get('d_a_fake', 0),
                   metrics.get('d_b_real', 0), metrics.get('d_b_fake', 0)]
    colors = ['#4CAF50', '#F44336', '#4CAF50', '#F44336']
    bars = axes[2].bar(disc_labels, disc_values, color=colors, edgecolor='white')
    axes[2].set_title('Discriminator Scores', fontweight='bold')
    axes[2].set_ylabel('Avg Score')
    for bar, val in zip(bars, disc_values):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'📊 Saved: {save_path}')


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_one_model(label, device):
    """Run full evaluation pipeline for a single CycleGAN model (benign or malignant)."""
    print(f"\n{'=' * 70}")
    print(f"  Evaluating CycleGAN model: {label}")
    print(f"{'=' * 70}")

    label_output_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(label_output_dir, exist_ok=True)

    # --- Setup ---
    opt = make_eval_options(label)
    opt.device = device
    opt.isTrain = False

    # --- Load CycleGAN model (both generators G_A and G_B) ---
    print(f"\n  Loading CycleGAN model ({label})...")
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    # --- Load discriminators separately ---
    print(f"\n  Loading discriminators ({label})...")
    opt_for_disc = make_eval_options(label)
    opt_for_disc.device = device
    opt_for_disc.isTrain = False
    opt_for_disc.gpu_ids = []
    netD_A, netD_B = load_discriminators(opt_for_disc, device)

    # --- Load dataset ---
    print(f"\n  Loading dataset ({label})...")
    opt_data = make_eval_options(label)
    opt_data.device = device
    opt_data.isTrain = False
    opt_data.phase = 'train'
    dataset = create_dataset(opt_data)
    print(f"   Dataset size: {len(dataset)}")

    # ── Collect samples ──────────────────────────────────────────────────────
    print(f"\n  Generating and evaluating {NUM_EVAL_SAMPLES} image pairs...")

    ssim_A_list, ssim_B_list = [], []
    psnr_A_list, psnr_B_list = [], []
    mse_A_list, mse_B_list = [], []

    real_B_tensors, fake_B_tensors = [], []
    real_A_tensors, fake_A_tensors = [], []

    real_B_for_disc, fake_B_for_disc = [], []
    real_A_for_disc, fake_A_for_disc = [], []

    benign_vis_samples = []
    malignant_vis_samples = []

    for i, data in enumerate(dataset):
        if i >= NUM_EVAL_SAMPLES:
            break

        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()

        real_A = visuals['real_A']
        fake_B = visuals['fake_B']
        rec_A = visuals['rec_A']
        real_B = visuals['real_B']
        fake_A = visuals['fake_A']
        rec_B = visuals['rec_B']

        np_real_A = tensor_to_numpy(real_A)
        np_rec_A = tensor_to_numpy(rec_A)
        np_real_B = tensor_to_numpy(real_B)
        np_rec_B = tensor_to_numpy(rec_B)

        ssim_A_list.append(compute_ssim(np_real_A, np_rec_A))
        psnr_A_list.append(compute_psnr(np_real_A, np_rec_A))
        mse_A_list.append(compute_mse(np_real_A, np_rec_A))

        ssim_B_list.append(compute_ssim(np_real_B, np_rec_B))
        psnr_B_list.append(compute_psnr(np_real_B, np_rec_B))
        mse_B_list.append(compute_mse(np_real_B, np_rec_B))

        real_B_tensors.append(real_B.detach())
        fake_B_tensors.append(fake_B.detach())
        real_A_tensors.append(real_A.detach())
        fake_A_tensors.append(fake_A.detach())

        real_B_for_disc.append(real_B.to(device))
        fake_B_for_disc.append(fake_B.to(device))
        real_A_for_disc.append(real_A.to(device))
        fake_A_for_disc.append(fake_A.to(device))

        if len(benign_vis_samples) < NUM_VIS_SAMPLES:
            benign_vis_samples.append({
                'real': real_A.detach(),
                'fake': fake_B.detach(),
                'rec': rec_A.detach()
            })
        if len(malignant_vis_samples) < NUM_VIS_SAMPLES:
            malignant_vis_samples.append({
                'real': real_B.detach(),
                'fake': fake_A.detach(),
                'rec': rec_B.detach()
            })

        if (i + 1) % 50 == 0:
            print(f"   Processed {i + 1}/{NUM_EVAL_SAMPLES} images...")

    # ── Aggregate metrics ────────────────────────────────────────────────────
    metrics = {
        'ssim_A': np.mean(ssim_A_list),
        'ssim_B': np.mean(ssim_B_list),
        'psnr_A': np.mean(psnr_A_list),
        'psnr_B': np.mean(psnr_B_list),
        'mse_A': np.mean(mse_A_list),
        'mse_B': np.mean(mse_B_list),
    }

    # ── FID Score ────────────────────────────────────────────────────────────
    print(f"\n  Computing FID scores for {label}...")
    try:
        inception = InceptionFeatureExtractor(device)

        real_B_feats = inception.extract_features(real_B_tensors)
        fake_B_feats = inception.extract_features(fake_B_tensors)
        fid_B = compute_fid(real_B_feats, fake_B_feats)
        metrics['fid_AtoB'] = fid_B

        real_A_feats = inception.extract_features(real_A_tensors)
        fake_A_feats = inception.extract_features(fake_A_tensors)
        fid_A = compute_fid(real_A_feats, fake_A_feats)
        metrics['fid_BtoA'] = fid_A

        print(f"   FID (A->B, real_B vs fake_B): {fid_B:.2f}")
        print(f"   FID (B->A, real_A vs fake_A): {fid_A:.2f}")
    except Exception as e:
        print(f"   FID computation failed: {e}")
        metrics['fid_AtoB'] = float('nan')
        metrics['fid_BtoA'] = float('nan')

    # ── Discriminator scores ─────────────────────────────────────────────────
    print(f"\n  Computing discriminator scores for {label}...")
    try:
        d_a_real, d_a_fake = compute_discriminator_scores(
            netD_A, real_B_for_disc, fake_B_for_disc)
        d_b_real, d_b_fake = compute_discriminator_scores(
            netD_B, real_A_for_disc, fake_A_for_disc)
        metrics['d_a_real'] = d_a_real
        metrics['d_a_fake'] = d_a_fake
        metrics['d_b_real'] = d_b_real
        metrics['d_b_fake'] = d_b_fake
        print(f"   D_A on real_B: {d_a_real:.4f}  |  D_A on fake_B: {d_a_fake:.4f}")
        print(f"   D_B on real_A: {d_b_real:.4f}  |  D_B on fake_A: {d_b_fake:.4f}")
    except Exception as e:
        print(f"   Discriminator scoring failed: {e}")
        metrics['d_a_real'] = metrics['d_a_fake'] = 0
        metrics['d_b_real'] = metrics['d_b_fake'] = 0

    # ── Print metrics summary ────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  METRICS SUMMARY — {label.upper()}")
    print(f"{'=' * 70}")
    print(f"  {'Metric':<30} {'A->B':<18} {'B->A':<18}")
    print(f"  {'-'*30} {'-'*18} {'-'*18}")
    print(f"  {'SSIM (cycle recon)':<30} {metrics['ssim_A']:<18.4f} {metrics['ssim_B']:<18.4f}")
    print(f"  {'PSNR (cycle recon)':<30} {metrics['psnr_A']:<18.4f} {metrics['psnr_B']:<18.4f}")
    print(f"  {'MSE  (cycle recon)':<30} {metrics['mse_A']:<18.6f} {metrics['mse_B']:<18.6f}")
    print(f"  {'FID':<30} {metrics.get('fid_AtoB', 'N/A'):<18} {metrics.get('fid_BtoA', 'N/A'):<18}")
    print(f"  {'D score (real)':<30} {metrics.get('d_a_real', 0):<18.4f} {metrics.get('d_b_real', 0):<18.4f}")
    print(f"  {'D score (fake)':<30} {metrics.get('d_a_fake', 0):<18.4f} {metrics.get('d_b_fake', 0):<18.4f}")
    print(f"{'=' * 70}")

    # ── Save visualizations ──────────────────────────────────────────────────
    print(f"\n  Saving visualizations for {label}...")

    save_translation_grid(
        benign_vis_samples,
        f'{label.capitalize()} — Domain A -> Domain B -> Reconstructed A',
        os.path.join(label, f'{label}_synthesis_AtoB_grid.png'),
        'Domain A -> Domain B'
    )

    save_translation_grid(
        malignant_vis_samples,
        f'{label.capitalize()} — Domain B -> Domain A -> Reconstructed B',
        os.path.join(label, f'{label}_synthesis_BtoA_grid.png'),
        'Domain B -> Domain A'
    )

    save_comparison_grid(
        benign_vis_samples, malignant_vis_samples,
        os.path.join(label, f'{label}_comparison_grid.png')
    )

    save_metrics_chart(metrics, os.path.join(label, f'{label}_metrics_summary.png'))

    print(f"\n  Results for {label} saved to: {label_output_dir}")
    return metrics


def main():
    print("=" * 70)
    print("  CycleGAN Evaluation & Visualization — Benign + Malignant")
    print("=" * 70)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n  Device: {device}")

    all_metrics = {}
    for label in LABELS:
        all_metrics[label] = evaluate_one_model(label, device)

    # ── Combined summary ─────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  COMBINED METRICS SUMMARY")
    print(f"{'=' * 70}")
    print(f"  {'Metric':<30} {'Benign':<18} {'Malignant':<18}")
    print(f"  {'-'*30} {'-'*18} {'-'*18}")
    for key, name in [('ssim_A', 'SSIM (A recon)'), ('ssim_B', 'SSIM (B recon)'),
                      ('psnr_A', 'PSNR (A recon)'), ('psnr_B', 'PSNR (B recon)'),
                      ('mse_A', 'MSE (A recon)'), ('mse_B', 'MSE (B recon)'),
                      ('fid_AtoB', 'FID (A->B)'), ('fid_BtoA', 'FID (B->A)')]:
        b_val = all_metrics['benign'].get(key, 'N/A')
        m_val = all_metrics['malignant'].get(key, 'N/A')
        fmt = '.6f' if 'mse' in key else '.4f' if isinstance(b_val, float) else ''
        if fmt:
            print(f"  {name:<30} {b_val:<18{fmt}} {m_val:<18{fmt}}")
        else:
            print(f"  {name:<30} {str(b_val):<18} {str(m_val):<18}")
    print(f"{'=' * 70}")
    print(f"\n  All results saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
