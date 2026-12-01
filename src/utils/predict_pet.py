# CT-to-PET inference script - CT input only

import torch
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.models.advanced_models import ImprovedUNetGenerator
from preprocessing_utils import DataPreprocessor


def create_petct_fusion(ct_np: np.ndarray, pet_np: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    ct_norm = (ct_np - ct_np.min()) / (ct_np.max() - ct_np.min() + 1e-8)
    pet_norm = (pet_np - pet_np.min()) / (pet_np.max() - pet_np.min() + 1e-8)
    
    ct_rgb = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    cmap = plt.cm.hot
    pet_rgb = cmap(pet_norm)[:, :, :3]
    
    fusion = (1 - alpha) * ct_rgb + alpha * pet_rgb
    return np.clip(fusion, 0, 1)


class CTPETPredictor:
    
    def __init__(self, checkpoint_path: str, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading model: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        config = checkpoint.get('config', {})
        features = config.get('features', 64)
        use_attention = config.get('use_attention', True)
        
        self.generator = ImprovedUNetGenerator(
            in_channels=1,
            out_channels=1,
            features=features,
            use_attention=use_attention
        ).to(self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.generator.eval()
        
        self.preprocessor = DataPreprocessor()
        print(f"Model loaded (epoch {checkpoint.get('epoch', 'unknown')})")
    
    @torch.no_grad()
    def predict_slice(self, ct_slice: np.ndarray) -> np.ndarray:
        ct_normalized, _ = self.preprocessor.process_ct_slice(ct_slice)
        ct_std = DataPreprocessor.standardize_to_normal(ct_normalized)
        
        ct_tensor = torch.from_numpy(ct_std).unsqueeze(0).unsqueeze(0).float().to(self.device)
        pet_tensor = self.generator(ct_tensor)
        
        return pet_tensor.cpu().numpy()[0, 0]
    
    @torch.no_grad()
    def predict_volume(self, ct_volume: np.ndarray) -> np.ndarray:
        print(f"Input CT volume: {ct_volume.shape}")
        pet_volume = np.zeros_like(ct_volume, dtype=np.float32)
        
        for i in tqdm(range(ct_volume.shape[0]), desc="Generating PET"):
            pet_volume[i] = self.predict_slice(ct_volume[i])
        
        return pet_volume
    
    def predict_and_save(self, ct_path: str, output_dir: str, 
                        visualize_slices=None, fusion_alpha: float = 0.5):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\nLoading CT: {ct_path}")
        ct_volume = np.load(ct_path)
        print(f"CT shape: {ct_volume.shape}, value range: [{ct_volume.min():.1f}, {ct_volume.max():.1f}]")
        
        pet_volume = self.predict_volume(ct_volume)
        print(f"Generated PET range: [{pet_volume.min():.4f}, {pet_volume.max():.4f}]")
        
        np.save(output_path / 'generated_pet.npy', pet_volume)
        print(f"PET saved to: {output_path / 'generated_pet.npy'}")
        
        if visualize_slices == 'all':
            visualize_slices = list(range(ct_volume.shape[0]))
        elif visualize_slices is None:
            visualize_slices = [
                ct_volume.shape[0] // 4,
                ct_volume.shape[0] // 2,
                ct_volume.shape[0] * 3 // 4
            ]
        
        self._visualize(ct_volume, pet_volume, output_path, visualize_slices, fusion_alpha)
        
        return pet_volume
    
    def _visualize(self, ct_volume, pet_volume, output_path, slice_indices, alpha):
        print(f"\nGenerating visualizations...")
        
        for idx in slice_indices:
            if idx >= ct_volume.shape[0]:
                continue
            
            ct_slice = ct_volume[idx]
            pet_slice = pet_volume[idx]
            
            ct_normalized, _ = self.preprocessor.process_ct_slice(ct_slice)
            ct_std = DataPreprocessor.standardize_to_normal(ct_normalized)
            
            fusion = create_petct_fusion(ct_std, pet_slice, alpha=alpha)
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(ct_std, cmap='gray')
            axes[0].set_title('CT Input')
            axes[0].axis('off')
            
            axes[1].imshow(pet_slice, cmap='hot')
            axes[1].set_title('Generated PET')
            axes[1].axis('off')
            
            axes[2].imshow(fusion)
            axes[2].set_title('PET-CT Fusion')
            axes[2].axis('off')
            
            plt.suptitle(f'Slice {idx}', fontsize=14)
            plt.tight_layout()
            plt.savefig(output_path / f'slice_{idx}.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"Visualizations saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='CT to PET inference - CT input only')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./prediction_output')
    parser.add_argument('--slices', type=int, nargs='+', default=None)
    parser.add_argument('--visualize_all', action='store_true')
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--device', type=str, default=None)
    
    args = parser.parse_args()
    
    device = torch.device(args.device) if args.device else None
    
    predictor = CTPETPredictor(args.checkpoint, device)
    
    visualize_slices = args.slices
    if args.visualize_all:
        visualize_slices = 'all'
    
    predictor.predict_and_save(
        ct_path=args.input,
        output_dir=args.output_dir,
        visualize_slices=visualize_slices,
        fusion_alpha=args.alpha
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
