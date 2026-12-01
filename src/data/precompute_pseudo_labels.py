# Precompute pseudo-labels script - Generate Target_A and Target_B pseudo-labels before training

import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
from typing import Tuple

from src.utils.preprocessing_utils import DataPreprocessor


class PseudoLabelPrecomputer:
    
    def __init__(self, blur_sigma: float = 5.0, high_suv_threshold: float = 0.3):
        self.blur_sigma = blur_sigma
        self.high_suv_threshold = high_suv_threshold
        
        kernel_size = int(6 * blur_sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        x = torch.arange(kernel_size).float() - kernel_size // 2
        gaussian_1d = torch.exp(-x ** 2 / (2 * blur_sigma ** 2))
        gaussian_2d = gaussian_1d.unsqueeze(0) * gaussian_1d.unsqueeze(1)
        gaussian_2d = gaussian_2d / gaussian_2d.sum()
        
        self.gaussian_kernel = gaussian_2d.unsqueeze(0).unsqueeze(0)
        self.padding = kernel_size // 2
        
        print(f"  Gaussian blur sigma: {blur_sigma}")
        print(f"  Kernel size: {kernel_size}x{kernel_size}")
        print(f"  High SUV threshold: {high_suv_threshold}")
    
    def compute_pseudo_labels(self, pet_normalized: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pet_standardized = (pet_normalized - 0.5) * 2.0
        
        pet_tensor = torch.from_numpy(pet_standardized).unsqueeze(0).unsqueeze(0).float()
        
        target_A = F.conv2d(pet_tensor, self.gaussian_kernel, padding=self.padding)
        target_A = torch.clamp(target_A, -1.0, 1.0)
        
        diff = pet_tensor - target_A
        
        high_suv_mask = (pet_tensor > self.high_suv_threshold).float()
        
        target_B = diff * high_suv_mask
        target_B = torch.clamp(target_B, -2.0, 2.0)
        
        target_A_np = target_A.squeeze().numpy()
        target_B_np = target_B.squeeze().numpy()
        
        target_A_np = (target_A_np + 1.0) / 2.0
        
        target_B_np = target_B_np / 2.0
        
        return target_A_np.astype(np.float32), target_B_np.astype(np.float32)


def precompute_for_directory(data_dir: str, blur_sigma: float, high_suv_threshold: float):
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"Error: Directory not found {data_dir}")
        return
    
    pet_files = sorted(list(data_path.glob("*_pet.npy")))
    
    if len(pet_files) == 0:
        print(f"Error: No PET files found in {data_dir}")
        return
    
    print(f"Found {len(pet_files)} patients")
    
    preprocessor = DataPreprocessor()
    precomputer = PseudoLabelPrecomputer(blur_sigma, high_suv_threshold)
    
    total_slices = 0
    
    for pet_file in tqdm(pet_files, desc="Processing patients"):
        patient_id = pet_file.stem.replace('_pet', '')
        
        pet_volume = np.load(pet_file)
        depth = pet_volume.shape[0]
        
        target_A_volume = []
        target_B_volume = []
        
        for i in range(depth):
            pet_slice = pet_volume[i]
            
            pet_normalized = preprocessor.normalize_pet(pet_slice)
            
            target_A, target_B = precomputer.compute_pseudo_labels(pet_normalized)
            
            target_A_volume.append(target_A)
            target_B_volume.append(target_B)
        
        target_A_volume = np.stack(target_A_volume, axis=0)
        target_B_volume = np.stack(target_B_volume, axis=0)
        
        target_A_path = data_path / f"{patient_id}_target_A.npy"
        target_B_path = data_path / f"{patient_id}_target_B.npy"
        
        np.save(target_A_path, target_A_volume)
        np.save(target_B_path, target_B_volume)
        
        total_slices += depth
    
    print(f"Precomputation done!")
    print(f"  Patients: {len(pet_files)}")
    print(f"  Total slices: {total_slices}")
    print(f"  Saved to: {data_dir}")
    print(f"  Format: *_target_A.npy, *_target_B.npy")


def main():
    parser = argparse.ArgumentParser(description='Precompute pseudo labels')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--blur_sigma', type=float, default=5.0)
    parser.add_argument('--high_suv_threshold', type=float, default=0.3)
    
    args = parser.parse_args()
    
    precompute_for_directory(
        args.data_dir,
        args.blur_sigma,
        args.high_suv_threshold
    )


if __name__ == "__main__":
    main()
