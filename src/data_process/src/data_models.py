# Core data models for CT-PET rigid registration system

from dataclasses import dataclass
from typing import Optional
import SimpleITK as sitk


@dataclass
class RegistrationConfig:
    learning_rate: float = 1.0
    num_iterations: int = 200
    sampling_percentage: float = 0.01
    histogram_bins: int = 50
    interpolator: int = sitk.sitkLinear
    default_pixel_value: float = 0.0
    z_axis_weight: float = 3.0
    use_stratified_sampling: bool = True


@dataclass
class RegistrationResult:
    transform: sitk.Transform
    final_metric_value: float
    registered_image: sitk.Image
    success: bool
    error_message: Optional[str] = None


@dataclass
class ImagePair:
    ct_path: str
    pet_path: str
    patient_id: Optional[str] = None
