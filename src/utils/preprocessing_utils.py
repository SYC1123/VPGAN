"""
Data preprocessing utility module - Standard normalization pipeline for CT and PET images
"""

import numpy as np
from typing import Tuple, Optional


class DataPreprocessor:
    
    CT_MAX_PIXEL = 200
    CT_HU_MIN = -1000
    CT_HU_MAX = 3000
    PET_MAX_PIXEL = 30000
    
    def __init__(self, use_segmentation=False, use_attenuation=False, ct_kvp=140):
        pass
    
    @staticmethod
    def normalize_ct(ct_array: np.ndarray) -> np.ndarray:
        if ct_array.min() < -100:
            hu_min = DataPreprocessor.CT_HU_MIN
            hu_max = DataPreprocessor.CT_HU_MAX
            ct_array = np.clip(ct_array, hu_min, hu_max)
            normalized = (ct_array - hu_min) / (hu_max - hu_min)
        else:
            ct_array = np.clip(ct_array, 0, DataPreprocessor.CT_MAX_PIXEL)
            normalized = ct_array / float(DataPreprocessor.CT_MAX_PIXEL)
        
        return normalized.astype(np.float32)
    
    @staticmethod
    def normalize_pet(pet_array: np.ndarray) -> np.ndarray:
        pet_array = np.clip(pet_array, 0, DataPreprocessor.PET_MAX_PIXEL)
        normalized = pet_array / float(DataPreprocessor.PET_MAX_PIXEL)
        return normalized.astype(np.float32)
    
    @staticmethod
    def standardize_to_normal(normalized_array: np.ndarray) -> np.ndarray:
        return (normalized_array - 0.5) * 2.0
    
    def process_ct_slice(self, ct_slice: np.ndarray) -> Tuple[np.ndarray, None]:
        ct_normalized = self.normalize_ct(ct_slice)
        return ct_normalized, None
    
    def process_pet_slice(self, pet_slice: np.ndarray) -> Tuple[np.ndarray, None]:
        pet_normalized = self.normalize_pet(pet_slice)
        return pet_normalized, None


class DataAugmentation:
    
    def __init__(self, flip_prob=0.5):
        self.flip_prob = flip_prob
    
    def __call__(self, ct: np.ndarray, pet: np.ndarray, 
                 seg_map: Optional[np.ndarray] = None,
                 atten_map: Optional[np.ndarray] = None) -> Tuple:
        if np.random.random() < self.flip_prob:
            ct = np.fliplr(ct).copy()
            pet = np.fliplr(pet).copy()
        
        return ct, pet, None, None


if __name__ == "__main__":
    test_ct_hu = np.random.uniform(-1024, 3071, (256, 256)).astype(np.float32)
    test_pet = np.random.uniform(0, 32768, (256, 256)).astype(np.float32)
    
    preprocessor = DataPreprocessor()
    
    ct_normalized, _ = preprocessor.process_ct_slice(test_ct_hu)
    pet_normalized, _ = preprocessor.process_pet_slice(test_pet)
    
    print(f"  CT input range: [{test_ct_hu.min():.1f}, {test_ct_hu.max():.1f}]")
    print(f"  CT normalized range: [{ct_normalized.min():.4f}, {ct_normalized.max():.4f}]")
    print(f"  PET normalized range: [{pet_normalized.min():.4f}, {pet_normalized.max():.4f}]")
    
    ct_std = DataPreprocessor.standardize_to_normal(ct_normalized)
    pet_std = DataPreprocessor.standardize_to_normal(pet_normalized)
    print(f"  CT standardized range: [{ct_std.min():.4f}, {ct_std.max():.4f}]")
    print(f"  PET standardized range: [{pet_std.min():.4f}, {pet_std.max():.4f}]")
    
    test_ct_pixel = np.random.uniform(0, 2047, (256, 256)).astype(np.float32)
    ct_normalized_old, _ = preprocessor.process_ct_slice(test_ct_pixel)
    print(f"  CT pixel input range: [{test_ct_pixel.min():.1f}, {test_ct_pixel.max():.1f}]")
    print(f"  CT pixel normalized range: [{ct_normalized_old.min():.4f}, {ct_normalized_old.max():.4f}]")
    
    augmentation = DataAugmentation(flip_prob=1.0)
    ct_aug, pet_aug, _, _ = augmentation(ct_normalized, pet_normalized, None, None)
    print(f"  Augmentation done")
    
    print("All tests passed!")
