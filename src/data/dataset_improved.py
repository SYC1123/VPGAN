"""
Improved dataset class - Pure CT-to-PET conversion
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import json

from src.utils.preprocessing_utils import DataPreprocessor, DataAugmentation as DataAugmentation


class ImprovedCTtoPETDataset(Dataset):
    
    def __init__(self, 
                 data_dir: str,
                 stage: str = 'train',
                 apply_augmentation: bool = True,
                 flip_prob: float = 0.5,
                 slice_range: Optional[Tuple[int, int]] = None,
                 scope_json: Optional[str] = None,
                 position_tolerance: float = 1.2):
        self.data_dir = Path(data_dir)
        self.stage = stage
        self.slice_range = slice_range
        self.position_tolerance = position_tolerance
        
        self.preprocessor = DataPreprocessor(
            use_segmentation=False,
            use_attenuation=False
        )
        
        self.apply_augmentation = apply_augmentation and (stage == 'train')
        if self.apply_augmentation:
            self.augmentation = DataAugmentation(flip_prob=flip_prob)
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
        print()
    
    def _load_all_slices(self):
        total_slices_before_filter = 0
        total_slices_after_filter = 0
        
        for ct_file, pet_file in zip(self.ct_files, self.pet_files):
            patient_id = ct_file.stem.replace('_ct', '')
            
            ct_volume = np.load(ct_file)
            pet_volume = np.load(pet_file)
            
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
                        
                        self.samples.append({
                            'patient_id': patient_id,
                            'slice_idx': i,
                            'axial_position': axial_position,
                            'ct': ct_slice,
                            'pet': pet_slice
                        })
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
                    
                    self.samples.append({
                        'patient_id': patient_id,
                        'slice_idx': i,
                        'axial_position': axial_position,
                        'ct': ct_slice,
                        'pet': pet_slice
                    })
                
            else:
                for i in range(depth):
                    ct_slice = ct_volume[i]
                    pet_slice = pet_volume[i]
                    
                    if np.sum(ct_slice > 0.1) < 1000:
                        continue
                    
                    axial_position = float(slice_positions[i]) if slice_positions is not None and i < len(slice_positions) else None
                    
                    self.samples.append({
                        'patient_id': patient_id,
                        'slice_idx': i,
                        'axial_position': axial_position,
                        'ct': ct_slice,
                        'pet': pet_slice
                    })
        
        if self.scope_ranges and total_slices_before_filter > 0:
            print(f"Filter stats: {total_slices_after_filter}/{total_slices_before_filter} "
                  f"({100*total_slices_after_filter/total_slices_before_filter:.1f}%)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        ct_slice = sample['ct'].copy()
        pet_slice = sample['pet'].copy()
        
        ct_normalized, _ = self.preprocessor.process_ct_slice(ct_slice)
        pet_normalized, _ = self.preprocessor.process_pet_slice(pet_slice)
        
        if self.apply_augmentation and self.augmentation is not None:
            ct_normalized, pet_normalized, _, _ = \
                self.augmentation(ct_normalized, pet_normalized, None, None)
        
        ct_standardized = DataPreprocessor.standardize_to_normal(ct_normalized)
        pet_standardized = DataPreprocessor.standardize_to_normal(pet_normalized)
        
        ct_tensor = torch.from_numpy(ct_standardized.copy()).unsqueeze(0).float()
        pet_tensor = torch.from_numpy(pet_standardized.copy()).unsqueeze(0).float()
        
        return {
            'ct': ct_tensor,
            'pet': pet_tensor,
            'patient_id': sample['patient_id'],
            'slice_idx': sample['slice_idx'],
            'axial_position': sample.get('axial_position')
        }



def create_improved_data_loaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 8,
    num_workers: int = 4,
    flip_prob: float = 0.5,
    slice_range: Optional[Tuple[int, int]] = None,
    scope_json: Optional[str] = None,
    position_tolerance: float = 1.2
) -> Tuple[DataLoader, DataLoader]:
    train_dataset = ImprovedCTtoPETDataset(
        data_dir=train_dir,
        stage='train',
        apply_augmentation=True,
        flip_prob=flip_prob,
        slice_range=slice_range,
        scope_json=scope_json,
        position_tolerance=position_tolerance
    )
    
    val_dataset = ImprovedCTtoPETDataset(
        data_dir=val_dir,
        stage='val',
        apply_augmentation=False,
        slice_range=slice_range,
        scope_json=scope_json,
        position_tolerance=position_tolerance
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
    print()
    
    return train_loader, val_loader


if __name__ == "__main__":
    print("Testing CT to PET dataset")
    
    train_dir = '../data_process/processed_data/train'
    val_dir = '../data_process/processed_data/validate'
    
    if not Path(train_dir).exists():
        print(f"Training data directory not found: {train_dir}")
    else:
        train_dataset = ImprovedCTtoPETDataset(
            data_dir=train_dir,
            stage='train'
        )
        
        if len(train_dataset) > 0:
            sample = train_dataset[0]
            print(f"\nSample info:")
            print(f"  CT shape: {sample['ct'].shape}")
            print(f"  PET shape: {sample['pet'].shape}")
            print(f"  CT range: [{sample['ct'].min():.4f}, {sample['ct'].max():.4f}]")
            print(f"  PET range: [{sample['pet'].min():.4f}, {sample['pet'].max():.4f}]")
        
        print("\nTest passed!")
    
    print("="*70)
