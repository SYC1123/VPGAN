# Resampler module: Resample moving images using transformation parameters

import SimpleITK as sitk


class Resampler:
    
    @staticmethod
    def resample(
        moving_image: sitk.Image,
        transform: sitk.Transform,
        reference_image: sitk.Image,
        interpolator: int = sitk.sitkLinear,
        default_pixel_value: float = 0.0
    ) -> sitk.Image:
        resampled_image = sitk.Resample(
            moving_image,
            reference_image.GetSize(),
            transform,
            interpolator,
            reference_image.GetOrigin(),
            reference_image.GetSpacing(),
            reference_image.GetDirection(),
            default_pixel_value,
            moving_image.GetPixelID()
        )
        
        return resampled_image
