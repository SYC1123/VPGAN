"""
Dataset class with precomputed pseudo-labels - Pure CT-to-PET conversion
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import json

from src.utils.preprocessing_utils import DataPreprocessor


class DataAugmentationWithPseudoLabels:
    
    def __init__(self, flip_prob: float = 0.5):
        self.flip_prob = flip_prob
    
    def __call__(self, ct: np.ndarray, pet: np.ndarray, 
                 target_A: Optional[np.ndarray], target_B: Optional[np.ndarray]):
        if np.random.random() < self.flip_prob:
            ct = np.flip(ct, axis=1).copy()
            pet = np.flip(pet, axis=1).copy()
            if target_A is not None:
                target_A = np.flip(target_A, axis=1).copy()
            if target_B is not None:
                target_B = np.flip(target_B, axis=1).copy()
        
        if np.random.random() < self.flip_prob:
            ct = np.flip(ct, axis=0).copy()
            pet = np.flip(pet, axis=0).copy()
            if target_A is not None:
                target_A = np.flip(target_A, axis=0).copy()
            if target_B is not None:
                target_B = np.flip(target_B, axis=0).copy()
        
        return ct, pet, target_A, target_B


class PrecomputedPseudoLabelDataset(Dataset):
    
    def __init__(self, 
                 data_dir: str,
                 stage: str = 'train',
                 apply_augmentation: bool = True,
                 flip_prob: float = 0.5,
                 slice_range: Optional[Tuple[int, int]] = None,
                 scope_json: Optional[str] = None,
                 position_tolerance: float = 1.2,
                 use_precomputed: bool = True):
        self.data_dir = Path(data_dir)
        self.stage = stage
        self.slice_range = slice_range
        self.position_tolerance = position_tolerance
        self.use_precomputed = use_precomputed
        
        self.preprocessor = DataPreprocessor(
            use_segmentation=False,
            use_attenuation=False
        )
        
        self.apply_augmentation = apply_augmentation and (stage == 'train')
        if self.apply_augmentation:
            self.augmentation = DataAugmentationWithPseudoLabels(flip_prob=flip_prob)
            print(f"Training augmentation enabled (flip prob: {flip_prob})")
        else:
            self.augmentation = None
        
        self.scope_ranges = None
        if scope_json:
            scope_path = Path(scope_json)
            if scope_path.exists():
                with open(scope_path, 'r') as f:
                    self.scope_ranges = json.load(f)
                print(f"Loaded {len(self.scope_ranges)} patient position scope configs")
        
        self._check_precomputed_availability()
        
        self.ct_files = sorted(list(self.data_dir.glob("*_ct.npy")))
        self.pet_files = sorted(list(self.data_dir.glob("*_pet.npy")))
        
        if len(self.ct_files) != len(self.pet_files):
            raise ValueError(f"CT files ({len(self.ct_files)}) != PET files ({len(self.pet_files)})")
        
        print(f"\nFound {len(self.ct_files)} patients")
        
        self.samples = []
        self._load_all_slices()
        
        print(f"\nDataset initialized ({stage.upper()})")
        print(f"Total samples: {len(self.samples)}")
        print(f"Augmentation: {'enabled' if self.apply_augmentation else 'disabled'}")
        print(f"Precomputed labels: {'enabled' if self.precomputed_available else 'disabled (computed on-the-fly)'}")
        print()
    
    def _check_precomputed_availability(self):
        if not self.use_precomputed:
            self.precomputed_available = False
            return
        
        target_A_files = list(self.data_dir.glob("*_target_A.npy"))
        target_B_files = list(self.data_dir.glob("*_target_B.npy"))
        
        if len(target_A_files) > 0 and len(target_B_files) > 0:
            self.precomputed_available = True
            print(f"Found {len(target_A_files)} precomputed pseudo-label files")
        else:
            self.precomputed_available = False
            print(f"Warning: precomputed pseudo-label files not found, will compute on-the-fly")
    
    def _load_all_slices(self):
        total_slices_before_filter = 0
        total_slices_after_filter = 0
        
        for ct_file, pet_file in zip(self.ct_files, self.pet_files):
            patient_id = ct_file.stem.replace('_ct', '')
            
            ct_volume = np.load(ct_file)
            pet_volume = np.load(pet_file)
            
            target_A_volume = None
            target_B_volume = None
            if self.precomputed_available:
                target_A_path = self.data_dir / f"{patient_id}_target_A.npy"
                target_B_path = self.data_dir / f"{patient_id}_target_B.npy"
                if target_A_path.exists() and target_B_path.exists():
                    target_A_volume = np.load(target_A_path)
                    target_B_volume = np.load(target_B_path)
            
            positions_file = self.data_dir / f"{patient_id}_positions.npy"
            if positions_file.exists():
                slice_positions = np.load(positions_file)
            else:
                slice_positions = None
            
            depth = ct_volume.shape[0]
            
            if self.scope_ranges and patient_id in self.scope_ranges:
                scope = self.scope_ranges[patient_id]
                target_start = scope['start']
                target_end = scope['end']
                
                if slice_positions is None:
                    print(f"  Warning: patient {patient_id}: scope configured but no position info, skipping")
                    continue
                
                slices_in_range = 0
                for i in range(depth):
                    if i >= len(slice_positions):
                        break
                    
                    axial_position = float(slice_positions[i])
                    
                    if (target_start - self.position_tolerance) <= axial_position <= (target_end + self.position_tolerance):
                        ct_slice = ct_volume[i]
                        pet_slice = pet_volume[i]
                        
                        if np.sum(ct_slice > 0.1) < 1000:
                            continue
                        
                        sample = {
                            'patient_id': patient_id,
                            'slice_idx': i,
                            'axial_position': axial_position,
                            'ct': ct_slice,
                            'pet': pet_slice
                        }
                        
                        if target_A_volume is not None and target_B_volume is not None:
                            sample['target_A'] = target_A_volume[i]
                            sample['target_B'] = target_B_volume[i]
                        
                        self.samples.append(sample)
                        slices_in_range += 1
                
                total_slices_before_filter += depth
                total_slices_after_filter += slices_in_range
                
            elif self.slice_range:
                start_idx = max(0, self.slice_range[0])
                end_idx = min(depth, self.slice_range[1])
                
                for i in range(start_idx, end_idx):
                    ct_slice = ct_volume[i]
                    pet_slice = pet_volume[i]
                    
                    if np.sum(ct_slice > 0.1) < 1000:
                        continue
                    
                    axial_position = float(slice_positions[i]) if slice_positions is not None and i < len(slice_positions) else None
                    
                    sample = {
                        'patient_id': patient_id,
                        'slice_idx': i,
                        'axial_position': axial_position,
                        'ct': ct_slice,
                        'pet': pet_slice
                    }
                    
                    if target_A_volume is not None and target_B_volume is not None:
                        sample['target_A'] = target_A_volume[i]
                        sample['target_B'] = target_B_volume[i]
                    
                    self.samples.append(sample)
                
            else:
                for i in range(depth):
                    ct_slice = ct_volume[i]
                    pet_slice = pet_volume[i]
                    
                    if np.sum(ct_slice > 0.1) < 1000:
                        continue
                    
                    axial_position = float(slice_positions[i]) if slice_positions is not None and i < len(slice_positions) else None
                    
                    sample = {
                        'patient_id': patient_id,
                        'slice_idx': i,
                        'axial_position': axial_position,
                        'ct': ct_slice,
                        'pet': pet_slice
                    }
                    
                    if target_A_volume is not None and target_B_volume is not None:
                        sample['target_A'] = target_A_volume[i]
                        sample['target_B'] = target_B_volume[i]
                    
                    self.samples.append(sample)
        
        if self.scope_ranges and total_slices_before_filter > 0:
            print(f"Filter stats: {total_slices_after_filter}/{total_slices_before_filter} "
                  f"({100*total_slices_after_filter/total_slices_before_filter:.1f}%)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        ct_slice = sample['ct'].copy()
        pet_slice = sample['pet'].copy()
        
        target_A = sample.get('target_A')
        target_B = sample.get('target_B')
        if target_A is not None:
            target_A = target_A.copy()
        if target_B is not None:
            target_B = target_B.copy()
        
        ct_normalized, _ = self.preprocessor.process_ct_slice(ct_slice)
        pet_normalized, _ = self.preprocessor.process_pet_slice(pet_slice)
        
        if self.apply_augmentation and self.augmentation is not None:
            ct_normalized, pet_normalized, target_A, target_B = \
                self.augmentation(ct_normalized, pet_normalized, target_A, target_B)
        
        ct_standardized = DataPreprocessor.standardize_to_normal(ct_normalized)
        pet_standardized = DataPreprocessor.standardize_to_normal(pet_normalized)
        
        ct_tensor = torch.from_numpy(ct_standardized.copy()).unsqueeze(0).float()
        pet_tensor = torch.from_numpy(pet_standardized.copy()).unsqueeze(0).float()
        
        result = {
            'ct': ct_tensor,
            'pet': pet_tensor,
            'patient_id': sample['patient_id'],
            'slice_idx': sample['slice_idx'],
            'axial_position': sample.get('axial_position')
        }
        
        if target_A is not None and target_B is not None:
            target_A_standardized = (target_A - 0.5) * 2.0
            target_B_restored = target_B * 2.0
            
            result['target_A'] = torch.from_numpy(target_A_standardized.copy()).unsqueeze(0).float()
            result['target_B'] = torch.from_numpy(target_B_restored.copy()).unsqueeze(0).float()
        
        return result



def create_precomputed_data_loaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 8,
    num_workers: int = 4,
    flip_prob: float = 0.5,
    slice_range: Optional[Tuple[int, int]] = None,
    scope_json: Optional[str] = None,
    position_tolerance: float = 1.2,
    use_precomputed: bool = True
) -> Tuple[DataLoader, DataLoader]:
    train_dataset = PrecomputedPseudoLabelDataset(
        data_dir=train_dir,
        stage='train',
        apply_augmentation=True,
        flip_prob=flip_prob,
        slice_range=slice_range,
        scope_json=scope_json,
        position_tolerance=position_tolerance,
        use_precomputed=use_precomputed
    )
    
    val_dataset = PrecomputedPseudoLabelDataset(
        data_dir=val_dir,
        stage='val',
        apply_augmentation=False,
        slice_range=slice_range,
        scope_json=scope_json,
        position_tolerance=position_tolerance,
        use_precomputed=use_precomputed
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\nData loaders created")
    print(f"Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"Batch size: {batch_size}")
    print(f"Precomputed: {'enabled' if train_dataset.precomputed_available else 'disabled'}")
    print()
    
    return train_loader, val_loader


if __name__ == "__main__":
    print("Testing precomputed pseudo-label dataset")
    
    train_dir = '../data_process/processed_data/train'
    
    if not Path(train_dir).exists():
        print(f"Training data directory not found: {train_dir}")
    else:
        dataset = PrecomputedPseudoLabelDataset(
            data_dir=train_dir,
            stage='train',
            use_precomputed=True
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"\nSample info:")
            print(f"  CT shape: {sample['ct'].shape}")
            print(f"  PET shape: {sample['pet'].shape}")
            print(f"  CT range: [{sample['ct'].min():.4f}, {sample['ct'].max():.4f}]")
            print(f"  PET range: [{sample['pet'].min():.4f}, {sample['pet'].max():.4f}]")
            
            if 'target_A' in sample:
                print(f"  target_A shape: {sample['target_A'].shape}")
                print(f"  target_A range: [{sample['target_A'].min():.4f}, {sample['target_A'].max():.4f}]")
            if 'target_B' in sample:
                print(f"  target_B shape: {sample['target_B'].shape}")
                print(f"  target_B range: [{sample['target_B'].min():.4f}, {sample['target_B'].max():.4f}]")
        
        print("\nTest passed!")
    
    print("="*70)
