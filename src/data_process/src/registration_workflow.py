# Main registration workflow module: Integrate all modules for a complete CT-PET rigid registration pipeline

from typing import Optional, Tuple
import SimpleITK as sitk

from .image_loader import ImageLoader
from .geometric_initializer import GeometricInitializer
from .registration_engine import RegistrationEngine
from .resampler import Resampler
from .data_models import RegistrationConfig, RegistrationResult


def register_ct_pet(
    ct_path: str,
    pet_path: str,
    config: Optional[RegistrationConfig] = None,
    ct_spacing: Optional[Tuple[float, float, float]] = None,
    ct_origin: Optional[Tuple[float, float, float]] = None,
    pet_spacing: Optional[Tuple[float, float, float]] = None,
    pet_origin: Optional[Tuple[float, float, float]] = None
) -> RegistrationResult:
    if config is None:
        config = RegistrationConfig()
    
    try:
        loader = ImageLoader()
        
        if ct_path.endswith('.npy'):
            if ct_spacing is None or ct_origin is None:
                raise ValueError(
                    "Loading .npy format CT image requires spacing and origin parameters"
                )
            ct_image = loader.load_npy_image(ct_path, ct_spacing, ct_origin)
        else:
            ct_image = loader.load_dicom_series(ct_path)
        
        if pet_path.endswith('.npy'):
            if pet_spacing is None or pet_origin is None:
                raise ValueError(
                    "Loading .npy format PET image requires spacing and origin parameters"
                )
            pet_image = loader.load_npy_image(pet_path, pet_spacing, pet_origin)
        else:
            pet_image = loader.load_dicom_series(pet_path)
        
        fixed_image = loader.convert_to_float32(ct_image)
        moving_image = loader.convert_to_float32(pet_image)
        
        initializer = GeometricInitializer()
        initial_transform = initializer.create_centering_transform(
            fixed_image, 
            moving_image
        )
        
        engine = RegistrationEngine()
        
        engine.setup_metric(
            sampling_percentage=config.sampling_percentage,
            histogram_bins=config.histogram_bins,
            use_stratified_sampling=config.use_stratified_sampling
        )
        
        engine.setup_optimizer(
            learning_rate=config.learning_rate,
            num_iterations=config.num_iterations,
            z_axis_weight=config.z_axis_weight
        )
        
        engine.setup_transform(initial_transform)
        
        final_transform = engine.execute(fixed_image, moving_image)
        
        final_metric_value = engine.get_metric_value()
        
        resampler = Resampler()
        registered_image = resampler.resample(
            moving_image=moving_image,
            transform=final_transform,
            reference_image=fixed_image,
            interpolator=config.interpolator,
            default_pixel_value=config.default_pixel_value
        )
        
        return RegistrationResult(
            transform=final_transform,
            final_metric_value=final_metric_value,
            registered_image=registered_image,
            success=True,
            error_message=None
        )
        
    except Exception as e:
        return RegistrationResult(
            transform=sitk.Euler3DTransform(),
            final_metric_value=float('inf'),
            registered_image=sitk.Image(),
            success=False,
            error_message=str(e)
        )
