# Model evaluation script - Pure CT-to-PET conversion

import torch
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips

from src.models.advanced_models import ImprovedUNetGenerator, DecoupledGenerator
from src.data.dataset_improved import ImprovedCTtoPETDataset
from torch.utils.data import DataLoader


DATA_RANGE = 2.0


def create_foreground_mask(pet_np: np.ndarray, threshold_percentile: float = 10.0) -> np.ndarray:
    pet_01 = (pet_np + 1) / 2
    
    threshold = np.percentile(pet_01, threshold_percentile)
    
    mask = pet_01 > threshold
    
    return mask


def compute_masked_metrics(
    img_real: np.ndarray, 
    img_fake: np.ndarray, 
    mask: np.ndarray,
    data_range: float = DATA_RANGE
) -> dict:
    real_masked = img_real[mask]
    fake_masked = img_fake[mask]
    
    mae = np.mean(np.abs(real_masked - fake_masked))
    
    mse = np.mean((real_masked - fake_masked) ** 2)
    
    if mse > 0:
        psnr_val = 10 * np.log10((data_range ** 2) / mse)
    else:
        psnr_val = 100.0
    
    return {
        'mae': mae,
        'mse': mse,
        'psnr': psnr_val
    }


def compute_masked_ssim(
    img_real: np.ndarray, 
    img_fake: np.ndarray, 
    mask: np.ndarray,
    data_range: float = DATA_RANGE
) -> float:
    ssim_val, ssim_map = ssim(
        img_real, img_fake, 
        data_range=data_range, 
        full=True
    )
    
    from scipy import ndimage
    eroded_mask = ndimage.binary_erosion(mask, iterations=5)
    
    if eroded_mask.sum() < 100:
        eroded_mask = mask
    
    if eroded_mask.sum() > 0:
        masked_ssim = ssim_map[eroded_mask].mean()
    else:
        masked_ssim = ssim_val
    
    return float(masked_ssim)


def create_petct_fusion(ct_display: np.ndarray, pet_display: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    ct_rgb = np.stack([ct_display, ct_display, ct_display], axis=-1)
    
    cmap = plt.cm.hot
    pet_rgb = cmap(pet_display)[:, :, :3]
    
    fusion = (1 - alpha) * ct_rgb + alpha * pet_rgb
    fusion = np.clip(fusion, 0, 1)
    
    return fusion


class ImprovedEvaluator:
    
    def __init__(self, checkpoint_path: str, data_dir: str, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading models: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        config = checkpoint.get('config', {})
        features = config.get('features', 64)
        use_attention = config.get('use_attention', True)
        fusion_resolution = config.get('fusion_resolution', 64)
        
        print(f"  Features: {features}")
        print(f"  Attention: {use_attention}")

        state_dict = checkpoint['generator_state_dict']
        is_decoupled = any(key.startswith('anatomy_branch') for key in state_dict.keys())

        if is_decoupled:
            print("  Detected architecture: DecoupledGenerator")
            self.generator = DecoupledGenerator(
                in_channels=1,
                out_channels=1,
                features=features,
                use_attention=use_attention,
                fusion_resolution=fusion_resolution
            ).to(self.device)
        else:
            print("  Detected architecture: ImprovedUNetGenerator")
            self.generator = ImprovedUNetGenerator(
                in_channels=1,
                out_channels=1,
                features=features,
                use_attention=use_attention
            ).to(self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.generator.eval()
        
        self.lpips_fn = lpips.LPIPS(net='vgg').to(self.device)
        self.lpips_fn.eval()
        
        print("Model loaded")
        
        print(f"\nLoading test dataset: {data_dir}")
        self.dataset = ImprovedCTtoPETDataset(
            data_dir=data_dir,
            stage='test',
            apply_augmentation=False
        )
        self.data_loader = DataLoader(self.dataset, batch_size=1, shuffle=False, num_workers=2)
        print(f"Test samples: {len(self.dataset)}")
        
    @torch.no_grad()
    def evaluate(self, use_foreground_mask: bool = True, mask_threshold_percentile: float = 5.0):
        print("\nStarting evaluation...")
        if use_foreground_mask:
            print(f"  Using foreground mask (threshold: {mask_threshold_percentile}% percentile)")
        
        mae_list = []
        mse_list = []
        psnr_list = []
        ssim_list = []
        lpips_list = []
        
        mae_masked_list = []
        mse_masked_list = []
        psnr_masked_list = []
        ssim_masked_list = []
        lpips_masked_list = []
        
        mask_ratio_list = []
        
        for batch in tqdm(self.data_loader, desc="Evaluating"):
            ct = batch['ct'].to(self.device)
            pet_real = batch['pet'].to(self.device)
            
            pet_fake = self.generator(ct)
            
            pet_real_np = pet_real.cpu().numpy().squeeze().astype(np.float64)
            pet_fake_np = pet_fake.cpu().numpy().squeeze().astype(np.float64)
            
            mae = np.mean(np.abs(pet_real_np - pet_fake_np))
            mse = np.mean((pet_real_np - pet_fake_np) ** 2)
            psnr_val = psnr(pet_real_np, pet_fake_np, data_range=DATA_RANGE)
            ssim_val = ssim(pet_real_np, pet_fake_np, data_range=DATA_RANGE)
            
            pet_real_lpips = pet_real.expand(-1, 3, -1, -1)
            pet_fake_lpips = pet_fake.expand(-1, 3, -1, -1)
            lpips_val = self.lpips_fn(pet_real_lpips, pet_fake_lpips).item()
            
            mae_list.append(mae)
            mse_list.append(mse)
            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)
            lpips_list.append(lpips_val)
            
            if use_foreground_mask:
                mask = create_foreground_mask(pet_real_np, threshold_percentile=mask_threshold_percentile)
                mask_ratio = mask.sum() / mask.size
                mask_ratio_list.append(mask_ratio)
                
                masked_metrics = compute_masked_metrics(pet_real_np, pet_fake_np, mask)
                mae_masked_list.append(masked_metrics['mae'])
                mse_masked_list.append(masked_metrics['mse'])
                psnr_masked_list.append(masked_metrics['psnr'])
                
                ssim_masked = compute_masked_ssim(pet_real_np, pet_fake_np, mask)
                ssim_masked_list.append(ssim_masked)
                
                mask_tensor = torch.from_numpy(mask).to(self.device).float()
                mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
                
                pet_real_masked = pet_real * mask_tensor + (-1) * (1 - mask_tensor)
                pet_fake_masked = pet_fake * mask_tensor + (-1) * (1 - mask_tensor)
                
                pet_real_masked_lpips = pet_real_masked.expand(-1, 3, -1, -1)
                pet_fake_masked_lpips = pet_fake_masked.expand(-1, 3, -1, -1)
                lpips_masked = self.lpips_fn(pet_real_masked_lpips, pet_fake_masked_lpips).item()
                lpips_masked_list.append(lpips_masked)
        
        results = {
            'MAE': float(np.mean(mae_list)),
            'MSE': float(np.mean(mse_list)),
            'PSNR': float(np.mean(psnr_list)),
            'SSIM': float(np.mean(ssim_list)),
            'LPIPS': float(np.mean(lpips_list)),
            'MAE_std': float(np.std(mae_list)),
            'MSE_std': float(np.std(mse_list)),
            'PSNR_std': float(np.std(psnr_list)),
            'SSIM_std': float(np.std(ssim_list)),
            'LPIPS_std': float(np.std(lpips_list)),
            'num_samples': len(mae_list)
        }
        
        if use_foreground_mask:
            results.update({
                'MAE_foreground': float(np.mean(mae_masked_list)),
                'MSE_foreground': float(np.mean(mse_masked_list)),
                'PSNR_foreground': float(np.mean(psnr_masked_list)),
                'SSIM_foreground': float(np.mean(ssim_masked_list)),
                'LPIPS_foreground': float(np.mean(lpips_masked_list)),
                'MAE_foreground_std': float(np.std(mae_masked_list)),
                'MSE_foreground_std': float(np.std(mse_masked_list)),
                'PSNR_foreground_std': float(np.std(psnr_masked_list)),
                'SSIM_foreground_std': float(np.std(ssim_masked_list)),
                'LPIPS_foreground_std': float(np.std(lpips_masked_list)),
                'foreground_ratio': float(np.mean(mask_ratio_list)),
                'mask_threshold_percentile': mask_threshold_percentile
            })
        
        return results
    
    @torch.no_grad()
    def visualize_samples(self, num_samples: int = 5, output_dir: str = './evaluation',
                          mask_threshold_percentile: float = 10.0):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating visualization samples...")
        
        indices = np.linspace(0, len(self.dataset) - 1, num_samples, dtype=int)
        
        for i, idx in enumerate(tqdm(indices, desc="Visualizing")):
            batch = self.dataset[idx]
            
            ct = batch['ct'].unsqueeze(0).to(self.device)
            pet_real = batch['pet'].unsqueeze(0).to(self.device)
            
            pet_fake = self.generator(ct)
            
            ct_np = ct.cpu().numpy().squeeze()
            pet_real_np = pet_real.cpu().numpy().squeeze()
            pet_fake_np = pet_fake.cpu().numpy().squeeze()
            
            mask = create_foreground_mask(pet_real_np, threshold_percentile=mask_threshold_percentile)
            mask_ratio = mask.sum() / mask.size
            
            pet_real_01 = (pet_real_np + 1) / 2
            pet_fake_01 = (pet_fake_np + 1) / 2
            ct_display = (ct_np + 1) / 2
            
            p_low, p_high = 1, 99.5
            real_low, real_high = np.percentile(pet_real_01, [p_low, p_high])
            fake_low, fake_high = np.percentile(pet_fake_01, [p_low, p_high])
            
            clip_low = min(real_low, fake_low)
            clip_high = max(real_high, fake_high)
            
            pet_real_display = np.clip(pet_real_01, clip_low, clip_high)
            pet_real_display = (pet_real_display - clip_low) / (clip_high - clip_low + 1e-8)
            
            pet_fake_display = np.clip(pet_fake_01, clip_low, clip_high)
            pet_fake_display = (pet_fake_display - clip_low) / (clip_high - clip_low + 1e-8)
            
            diff = np.abs(pet_real_np - pet_fake_np)
            
            diff_masked = diff.copy()
            diff_masked[~mask] = 0
            
            mask_overlay_real = np.stack([pet_real_display, pet_real_display, pet_real_display], axis=-1)
            mask_overlay_fake = np.stack([pet_fake_display, pet_fake_display, pet_fake_display], axis=-1)
            
            from scipy import ndimage
            mask_boundary = mask ^ ndimage.binary_erosion(mask, iterations=2)
            mask_overlay_real[mask_boundary] = [0, 1, 0]
            mask_overlay_fake[mask_boundary] = [0, 1, 0]
            
            real_petct = create_petct_fusion(ct_display, pet_real_display, alpha=0.75)
            gen_petct = create_petct_fusion(ct_display, pet_fake_display, alpha=0.75)
            
            fig, axes = plt.subplots(3, 3, figsize=(15, 15))
            
            axes[0, 0].imshow(ct_display, cmap='gray', vmin=0, vmax=1)
            axes[0, 0].set_title('CT Input', fontsize=12)
            axes[0, 0].axis('off')
            
            im_real = axes[0, 1].imshow(pet_real_display, cmap='hot', vmin=0, vmax=1)
            axes[0, 1].set_title('Real PET', fontsize=12)
            axes[0, 1].axis('off')
            plt.colorbar(im_real, ax=axes[0, 1], fraction=0.046, pad=0.04)
            
            im_fake = axes[0, 2].imshow(pet_fake_display, cmap='hot', vmin=0, vmax=1)
            axes[0, 2].set_title('Generated PET', fontsize=12)
            axes[0, 2].axis('off')
            plt.colorbar(im_fake, ax=axes[0, 2], fraction=0.046, pad=0.04)
            
            axes[1, 0].imshow(mask, cmap='gray', vmin=0, vmax=1)
            axes[1, 0].set_title(f'Foreground Mask ({mask_ratio*100:.1f}%)', fontsize=12)
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(mask_overlay_real)
            axes[1, 1].set_title('Real PET + Mask Boundary', fontsize=12)
            axes[1, 1].axis('off')
            
            axes[1, 2].imshow(mask_overlay_fake)
            axes[1, 2].set_title('Generated PET + Mask Boundary', fontsize=12)
            axes[1, 2].axis('off')
            
            im_diff = axes[2, 0].imshow(diff, cmap='jet')
            axes[2, 0].set_title('Difference (Full)', fontsize=12)
            axes[2, 0].axis('off')
            plt.colorbar(im_diff, ax=axes[2, 0], fraction=0.046, pad=0.04)
            
            im_diff_masked = axes[2, 1].imshow(diff_masked, cmap='jet', vmin=0, vmax=diff.max())
            axes[2, 1].set_title('Difference (Masked)', fontsize=12)
            axes[2, 1].axis('off')
            plt.colorbar(im_diff_masked, ax=axes[2, 1], fraction=0.046, pad=0.04)
            
            axes[2, 2].imshow(gen_petct)
            axes[2, 2].set_title('Generated PET-CT Fusion', fontsize=12)
            axes[2, 2].axis('off')
            
            mae_full = np.mean(diff)
            psnr_full = psnr(pet_real_np, pet_fake_np, data_range=DATA_RANGE)
            ssim_full = ssim(pet_real_np, pet_fake_np, data_range=DATA_RANGE)
            
            masked_metrics = compute_masked_metrics(pet_real_np, pet_fake_np, mask)
            ssim_masked = compute_masked_ssim(pet_real_np, pet_fake_np, mask)
            
            title_line1 = f'Sample {i+1} | Full Image: MAE={mae_full:.4f}, PSNR={psnr_full:.2f}dB, SSIM={ssim_full:.4f}'
            title_line2 = f'Foreground Only: MAE={masked_metrics["mae"]:.4f}, PSNR={masked_metrics["psnr"]:.2f}dB, SSIM={ssim_masked:.4f}'
            plt.suptitle(f'{title_line1}\n{title_line2}', fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(output_path / f'sample_{i+1}.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"Visualization samples saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Model evaluation')
    
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--test_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./evaluation')
    parser.add_argument('--num_samples', type=int, default=5)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--no_foreground_mask', action='store_true')
    parser.add_argument('--mask_threshold', type=float, default=10.0)
    
    args = parser.parse_args()
    
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*70)
    print("Model evaluation")
    print("="*70)
    
    evaluator = ImprovedEvaluator(
        checkpoint_path=args.checkpoint,
        data_dir=args.test_dir,
        device=device
    )
    
    use_foreground_mask = not args.no_foreground_mask
    results = evaluator.evaluate(
        use_foreground_mask=use_foreground_mask,
        mask_threshold_percentile=args.mask_threshold
    )
    
    print(f"\nSamples: {results['num_samples']}")
    
    print(f"\n[Full image metrics]")
    print(f"  MAE:   {results['MAE']:.6f} +/- {results['MAE_std']:.6f}")
    print(f"  MSE:   {results['MSE']:.6f} +/- {results['MSE_std']:.6f}")
    print(f"  PSNR:  {results['PSNR']:.2f} +/- {results['PSNR_std']:.2f} dB")
    print(f"  SSIM:  {results['SSIM']:.4f} +/- {results['SSIM_std']:.4f}")
    print(f"  LPIPS: {results['LPIPS']:.4f} +/- {results['LPIPS_std']:.4f}")
    
    if use_foreground_mask:
        print(f"\n[Foreground metrics] (foreground ratio: {results['foreground_ratio']*100:.1f}%)")
        print(f"  MAE:   {results['MAE_foreground']:.6f} +/- {results['MAE_foreground_std']:.6f}")
        print(f"  MSE:   {results['MSE_foreground']:.6f} +/- {results['MSE_foreground_std']:.6f}")
        print(f"  PSNR:  {results['PSNR_foreground']:.2f} +/- {results['PSNR_foreground_std']:.2f} dB")
        print(f"  SSIM:  {results['SSIM_foreground']:.4f} +/- {results['SSIM_foreground_std']:.4f}")
        print(f"  LPIPS: {results['LPIPS_foreground']:.4f} +/- {results['LPIPS_foreground_std']:.4f}")
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / 'evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path / 'evaluation_results.json'}")
    
    if args.num_samples > 0:
        evaluator.visualize_samples(
            num_samples=args.num_samples, 
            output_dir=args.output_dir,
            mask_threshold_percentile=args.mask_threshold
        )
    
    print("\nEvaluation done!")


if __name__ == "__main__":
    main()
