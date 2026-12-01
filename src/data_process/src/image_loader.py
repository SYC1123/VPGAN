# Image loading and preprocessing module for CT-PET registration

import os
from typing import Tuple, Optional
import SimpleITK as sitk
import numpy as np


class ImageLoader:
    
    def load_dicom_series(self, directory_path: str) -> sitk.Image:
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        if not os.path.isdir(directory_path):
            raise ValueError(f"Path is not a directory: {directory_path}")
        
        try:
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(directory_path)
            
            if not dicom_names:
                raise ValueError(f"No DICOM files found in directory: {directory_path}")
            
            reader.SetFileNames(dicom_names)
            image = reader.Execute()
            
            if image.GetDimension() != 3:
                raise ValueError(
                    f"Expected 3D image, got {image.GetDimension()}D image"
                )
            
            return image
            
        except Exception as e:
            if isinstance(e, (FileNotFoundError, ValueError)):
                raise
            raise RuntimeError(f"Failed to read DICOM series: {str(e)}") from e
    
    def load_npy_image(
        self, 
        file_path: str, 
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float]
    ) -> sitk.Image:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not file_path.endswith('.npy'):
            raise ValueError(f"File must have .npy extension: {file_path}")
        
        try:
            array = np.load(file_path)
            
            if array.ndim != 3:
                raise ValueError(
                    f"Expected 3D array, got {array.ndim}D array"
                )
            
            if len(spacing) != 3:
                raise ValueError(
                    f"Spacing must have 3 elements, got {len(spacing)}"
                )
            if len(origin) != 3:
                raise ValueError(
                    f"Origin must have 3 elements, got {len(origin)}"
                )
            
            image = sitk.GetImageFromArray(array)
            
            image.SetSpacing(spacing)
            image.SetOrigin(origin)
            
            return image
            
        except Exception as e:
            if isinstance(e, (FileNotFoundError, ValueError)):
                raise
            raise RuntimeError(f"Failed to load .npy file: {str(e)}") from e
    
    def convert_to_float32(self, image: sitk.Image) -> sitk.Image:
        if not isinstance(image, sitk.Image):
            raise ValueError("Input must be a SimpleITK Image object")
        
        return sitk.Cast(image, sitk.sitkFloat32)

    def crop_axial_range(
        self,
        image: sitk.Image,
        axial_min: float,
        axial_max: float
    ) -> sitk.Image:
        if axial_min > axial_max:
            axial_min, axial_max = axial_max, axial_min
        
        origin = image.GetOrigin()
        spacing = image.GetSpacing()
        size = image.GetSize()
        
        z_origin = origin[2]
        z_spacing = spacing[2]
        z_size = size[2]
        z_end = z_origin + (z_size - 1) * z_spacing
        
        start_idx = int((axial_min - z_origin) / z_spacing)
        end_idx = int((axial_max - z_origin) / z_spacing)
        
        start_idx = max(0, start_idx)
        end_idx = min(z_size - 1, end_idx)
        
        if start_idx > end_idx:
            raise ValueError(
                f"Axial range [{axial_min}, {axial_max}] is outside image bounds "
                f"[{z_origin}, {z_end}]"
            )
        
        crop_start = [0, 0, start_idx]
        crop_size = [size[0], size[1], end_idx - start_idx + 1]
        
        cropped = sitk.RegionOfInterest(image, crop_size, crop_start)
        
        return cropped
