# ResultSaver module: Save registration results and transformation parameters

import os
import SimpleITK as sitk
from pathlib import Path


class ResultSaver:
    
    @staticmethod
    def save_image(image: sitk.Image, file_path: str) -> None:
        if not (file_path.endswith('.nii') or file_path.endswith('.nii.gz')):
            raise ValueError(
                f"Unsupported image format: {file_path}. "
                f"Only .nii or .nii.gz formats are supported"
            )
        
        output_dir = os.path.dirname(file_path)
        if output_dir and not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir, exist_ok=True)
            except PermissionError as e:
                raise PermissionError(
                    f"Cannot create directory {output_dir}: Permission denied"
                ) from e
            except OSError as e:
                raise OSError(
                    f"Cannot create directory {output_dir}: {str(e)}"
                ) from e
        
        if output_dir and not os.access(output_dir or '.', os.W_OK):
            raise PermissionError(
                f"No write permission: {output_dir or 'current directory'}"
            )
        
        try:
            sitk.WriteImage(image, file_path)
        except RuntimeError as e:
            if "disk" in str(e).lower() or "space" in str(e).lower():
                raise OSError(
                    f"Failed to save image, possibly insufficient disk space: {str(e)}"
                ) from e
            else:
                raise OSError(
                    f"Failed to save image: {str(e)}"
                ) from e
    
    @staticmethod
    def save_transform(transform: sitk.Transform, file_path: str) -> None:
        if not file_path.endswith('.tfm'):
            raise ValueError(
                f"Unsupported transform format: {file_path}. "
                f"Only .tfm format is supported"
            )
        
        output_dir = os.path.dirname(file_path)
        if output_dir and not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir, exist_ok=True)
            except PermissionError as e:
                raise PermissionError(
                    f"Cannot create directory {output_dir}: Permission denied"
                ) from e
            except OSError as e:
                raise OSError(
                    f"Cannot create directory {output_dir}: {str(e)}"
                ) from e
        
        if output_dir and not os.access(output_dir or '.', os.W_OK):
            raise PermissionError(
                f"No write permission: {output_dir or 'current directory'}"
            )
        
        try:
            sitk.WriteTransform(transform, file_path)
        except RuntimeError as e:
            if "disk" in str(e).lower() or "space" in str(e).lower():
                raise OSError(
                    f"Failed to save transform, possibly insufficient disk space: {str(e)}"
                ) from e
            else:
                raise OSError(
                    f"Failed to save transform: {str(e)}"
                ) from e
