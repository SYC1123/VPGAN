# Improved models inference script - Real-world scenario (CT input only)

import torch
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2 as cv

from src.models.advanced_models import ImprovedUNetGenerator
from src.utils.preprocessing_utils import DataPreprocessor


class ImprovedCTtoPETInference:
    
    def __init__(self, checkpoint_path: str, device=None, 
                 ct_kvp: int = 140,
                 segmentation_strategy: str = 'zeros'):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ct_kvp = ct_kvp
        self.segmentation_strategy = segmentation_strategy
        
        self.preprocessor = DataPreprocessor(
            use_segmentation=False,
            use_attenuation=True,
            ct_kvp=ct_kvp
        )
        
        print(f"Loading models: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        config = checkpoint.get('config', {})
        features = config.get('features', 64)
        use_attention = config.get('use_attention', True)
        use_domain_knowledge = config.get('use_domain_knowledge', True)
        
        print(f"  Features: {features}")
        print(f"  Attention: {use_attention}")
        print(f"  Domain knowledge: {use_domain_knowledge}")
        print(f"  Segmentation strategy: {segmentation_strategy}")
        
        self.generator = ImprovedUNetGenerator(
            in_channels=1,
            out_channels=1,
            features=features,
            use_attention=use_attention,
            use_domain_knowledge=use_domain_knowledge
        ).to(self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.generator.eval()
        
        self.use_domain_knowledge = use_domain_knowledge
        
        print(f"Model loaded (trained at epoch {checkpoint['epoch']})")
    
    def generate_pseudo_segmentation(self, ct_slice: np.ndarray, 
                                     pet_prediction: np.ndarray = None) -> np.ndarray:
        H, W = ct_slice.shape
        
        if self.segmentation_strategy == 'zeros':
            return np.zeros((H, W), dtype=np.float32)
        
        elif self.segmentation_strategy == 'ones':
            return np.ones((H, W), dtype=np.float32)
        
        elif self.segmentation_strategy == 'threshold':
            ct_hu = ct_slice * 2047 - 1024
            
            soft_tissue_mask = (ct_hu > -100) & (ct_hu < 200)
            
            valid_mask = soft_tissue_mask.astype(np.float32)
            
            return valid_mask
        
        elif self.segmentation_strategy == 'predict':
            if pet_prediction is None:
                return np.zeros((H, W), dtype=np.float32)
            else:
                pet_255 = ((pet_prediction + 1) / 2 * 255).astype(np.uint8)
                _, thresh = cv.threshold(pet_255, 100, 255, 0)
                pseudo_seg = (thresh > 0).astype(np.float32)
                return pseudo_seg
        
        else:
            raise ValueError(f"Unknown segmentation strategy: {self.segmentation_strategy}")
    
    @torch.no_grad()
    def predict_slice(self, ct_slice: np.ndarray, 
                     return_intermediate: bool = False) -> dict:
        ct_normalized, attenuation_map = self.preprocessor.process_ct_slice(ct_slice)
        
        pseudo_seg = self.generate_pseudo_segmentation(ct_normalized)
        
        ct_tensor = torch.from_numpy(ct_normalized).unsqueeze(0).unsqueeze(0).float().to(self.device)
        ct_tensor = ct_tensor * 2 - 1
        
        seg_tensor = torch.from_numpy(pseudo_seg).unsqueeze(0).unsqueeze(0).float().to(self.device)
        att_tensor = torch.from_numpy(attenuation_map).unsqueeze(0).unsqueeze(0).float().to(self.device)
        
        if self.use_domain_knowledge:
            pet_tensor = self.generator(ct_tensor, seg_tensor, att_tensor)
        else:
            pet_tensor = self.generator(ct_tensor, None, None)
        
        pet_pred = pet_tensor.cpu().numpy()[0, 0]
        
        if self.segmentation_strategy == 'predict':
            refined_seg = self.generate_pseudo_segmentation(ct_normalized, pet_pred)
            seg_tensor = torch.from_numpy(refined_seg).unsqueeze(0).unsqueeze(0).float().to(self.device)
            
            if self.use_domain_knowledge:
                pet_tensor = self.generator(ct_tensor, seg_tensor, att_tensor)
            else:
                pet_tensor = self.generator(ct_tensor, None, None)
            
            pet_pred = pet_tensor.cpu().numpy()[0, 0]
            pseudo_seg = refined_seg
        
        pet_pred_01 = (pet_pred + 1) / 2
        
        result = {'pet': pet_pred_01}
        
        if return_intermediate:
            result['ct_normalized'] = ct_normalized
            result['segmentation'] = pseudo_seg
            result['attenuation'] = attenuation_map
        
        return result
    
    @torch.no_grad()
    def predict_volume(self, ct_volume: np.ndarray, 
                      show_progress: bool = True) -> np.ndarray:
        print(f"Predicting volume shape: {ct_volume.shape}")
        print(f"Using strategy: {self.segmentation_strategy}")
        
        pet_volume = np.zeros_like(ct_volume, dtype=np.float32)
        
        iterator = tqdm(range(ct_volume.shape[0]), desc="Generating PET slices") if show_progress else range(ct_volume.shape[0])
        
        for i in iterator:
            result = self.predict_slice(ct_volume[i], return_intermediate=False)
            pet_volume[i] = result['pet']
        
        return pet_volume
    
    def predict_from_npy(self, ct_npy_path: str, output_dir: str = None,
                        visualize_slices: list = None) -> np.ndarray:
        print(f"\nLoading CT data: {ct_npy_path}")
        
        ct_volume = np.load(ct_npy_path)
        print(f"CT volume shape: {ct_volume.shape}")
        print(f"CT value range: [{ct_volume.min():.1f}, {ct_volume.max():.1f}]")
        
        pet_volume = self.predict_volume(ct_volume)
        
        print(f"Prediction done!")
        print(f"PET volume shape: {pet_volume.shape}")
        print(f"PET value range: [{pet_volume.min():.4f}, {pet_volume.max():.4f}]")
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            np.save(output_path / 'generated_pet.npy', pet_volume)
            print(f"PET volume saved to: {output_path / 'generated_pet.npy'}")
            
            if visualize_slices is None:
                visualize_slices = [
                    ct_volume.shape[0] // 4,
                    ct_volume.shape[0] // 2,
                    ct_volume.shape[0] * 3 // 4
                ]
            
            self._visualize_results(ct_volume, pet_volume, output_path, visualize_slices)
        
        return pet_volume
    
    def _visualize_results(self, ct_volume, pet_volume, output_path, slice_indices):
        print(f"\nGenerating visualizations...")
        
        for idx in slice_indices:
            result = self.predict_slice(ct_volume[idx], return_intermediate=True)
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            
            axes[0, 0].imshow(result['ct_normalized'], cmap='gray')
            axes[0, 0].set_title('CT Input')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(result['pet'], cmap='hot')
            axes[0, 1].set_title('Generated PET')
            axes[0, 1].axis('off')
            
            axes[0, 2].imshow(result['attenuation'], cmap='viridis')
            axes[0, 2].set_title('CT Attenuation Map\n(computed from CT)')
            axes[0, 2].axis('off')
            
            axes[1, 0].imshow(result['segmentation'], cmap='binary')
            axes[1, 0].set_title(f'Pseudo Segmentation\n(strategy: {self.segmentation_strategy})')
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(result['ct_normalized'], cmap='gray', alpha=0.7)
            axes[1, 1].imshow(result['pet'], cmap='hot', alpha=0.5)
            axes[1, 1].set_title('CT-PET Overlay')
            axes[1, 1].axis('off')
            
            info_text = f"Slice {idx}/{ct_volume.shape[0]}\n\n"
            info_text += f"CT stats:\n"
            info_text += f"  mean: {result['ct_normalized'].mean():.4f}\n"
            info_text += f"  std: {result['ct_normalized'].std():.4f}\n\n"
            info_text += f"PET stats:\n"
            info_text += f"  mean: {result['pet'].mean():.4f}\n"
            info_text += f"  std: {result['pet'].std():.4f}\n"
            info_text += f"  max: {result['pet'].max():.4f}\n\n"
            info_text += f"Segmentation coverage:\n"
            info_text += f"  {(result['segmentation'] > 0).sum() / result['segmentation'].size * 100:.1f}%"
            
            axes[1, 2].text(0.1, 0.5, info_text, fontsize=10, 
                          verticalalignment='center', family='monospace')
            axes[1, 2].axis('off')
            
            plt.suptitle(f'Inference Result - Slice {idx} | Strategy: {self.segmentation_strategy}', 
                        fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            plt.savefig(output_path / f'slice_{idx}_visualization.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"Visualizations saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Improved models inference - real-world scenario (CT only)')
    
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./inference_output')
    
    parser.add_argument('--ct_kvp', type=int, default=140, choices=[80, 100, 120, 140])
    parser.add_argument('--segmentation_strategy', type=str, default='predict',
                       choices=['zeros', 'ones', 'threshold', 'predict'])
    parser.add_argument('--visualize_slices', type=int, nargs='+', default=None)
    parser.add_argument('--device', type=str, default=None)
    
    args = parser.parse_args()
    
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    inferencer = ImprovedCTtoPETInference(
        checkpoint_path=args.checkpoint,
        device=device,
        ct_kvp=args.ct_kvp,
        segmentation_strategy=args.segmentation_strategy
    )
    
    pet_volume = inferencer.predict_from_npy(
        ct_npy_path=args.input,
        output_dir=args.output_dir,
        visualize_slices=args.visualize_slices
    )
    
    print("\nInference complete!")
    print(f"  - Attenuation map: computed from CT automatically")
    print(f"  - Segmentation: using '{args.segmentation_strategy}' strategy")
    print("Note: segmentation is approximate without real PET.")
    print("Recommended strategy: 'predict' for best results.")


if __name__ == "__main__":
    main()
