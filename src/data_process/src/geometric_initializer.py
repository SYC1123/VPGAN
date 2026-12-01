# Geometric initialization module for CT-PET registration

from typing import Tuple
import SimpleITK as sitk


class GeometricInitializer:
    
    def compute_center(self, image: sitk.Image) -> Tuple[float, float, float]:
        if not isinstance(image, sitk.Image):
            raise ValueError("Input must be a SimpleITK Image object")
        
        if image.GetDimension() != 3:
            raise ValueError(
                f"Expected 3D image, got {image.GetDimension()}D image"
            )
        
        size = image.GetSize()
        spacing = image.GetSpacing()
        origin = image.GetOrigin()
        
        center_x = origin[0] + (size[0] - 1) / 2.0 * spacing[0]
        center_y = origin[1] + (size[1] - 1) / 2.0 * spacing[1]
        center_z = origin[2] + (size[2] - 1) / 2.0 * spacing[2]
        
        return (center_x, center_y, center_z)
    
    def create_centering_transform(
        self, 
        fixed_image: sitk.Image, 
        moving_image: sitk.Image
    ) -> sitk.Euler3DTransform:
        if not isinstance(fixed_image, sitk.Image):
            raise ValueError("fixed_image must be a SimpleITK Image object")
        
        if not isinstance(moving_image, sitk.Image):
            raise ValueError("moving_image must be a SimpleITK Image object")
        
        if fixed_image.GetDimension() != 3:
            raise ValueError(
                f"Expected 3D fixed_image, got {fixed_image.GetDimension()}D image"
            )
        
        if moving_image.GetDimension() != 3:
            raise ValueError(
                f"Expected 3D moving_image, got {moving_image.GetDimension()}D image"
            )
        
        initial_transform = sitk.Euler3DTransform()
        
        initial_transform = sitk.CenteredTransformInitializer(
            fixed_image,
            moving_image,
            initial_transform,
            sitk.CenteredTransformInitializerFilter.GEOMETRY
        )
        
        return initial_transform
