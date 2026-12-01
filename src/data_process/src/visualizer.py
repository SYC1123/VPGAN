# Visualizer module: Generate visual images for registration quality evaluation

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from typing import Literal


class Visualizer:
    
    @staticmethod
    def create_overlay(
        fixed_image: sitk.Image,
        moving_image: sitk.Image,
        slice_index: int,
        axis: Literal['axial', 'coronal', 'sagittal'] = 'axial',
        show_position: bool = False
    ) -> np.ndarray:
        if axis not in ['axial', 'coronal', 'sagittal']:
            raise ValueError(f"Invalid axis: {axis}. Must be 'axial', 'coronal', or 'sagittal'")
        
        fixed_array = sitk.GetArrayFromImage(fixed_image)
        moving_array = sitk.GetArrayFromImage(moving_image)
        
        if axis == 'axial':
            if slice_index < 0 or slice_index >= fixed_array.shape[0]:
                raise ValueError(f"Slice index {slice_index} out of range for axis {axis} (0-{fixed_array.shape[0]-1})")
            fixed_slice = fixed_array[slice_index, :, :]
            moving_slice = moving_array[slice_index, :, :]
        elif axis == 'coronal':
            if slice_index < 0 or slice_index >= fixed_array.shape[1]:
                raise ValueError(f"Slice index {slice_index} out of range for axis {axis} (0-{fixed_array.shape[1]-1})")
            fixed_slice = fixed_array[:, slice_index, :]
            moving_slice = moving_array[:, slice_index, :]
        else:
            if slice_index < 0 or slice_index >= fixed_array.shape[2]:
                raise ValueError(f"Slice index {slice_index} out of range for axis {axis} (0-{fixed_array.shape[2]-1})")
            fixed_slice = fixed_array[:, :, slice_index]
            moving_slice = moving_array[:, :, slice_index]
        
        fixed_normalized = Visualizer._normalize_image(fixed_slice)
        moving_normalized = Visualizer._normalize_image(moving_slice)
        
        overlay = np.zeros((*fixed_normalized.shape, 3), dtype=np.float32)
        overlay[:, :, 0] = fixed_normalized * 0.7 + moving_normalized * 0.3
        overlay[:, :, 1] = fixed_normalized * 0.7
        overlay[:, :, 2] = fixed_normalized * 0.7
        
        overlay = np.clip(overlay, 0, 1)
        
        if show_position and axis == 'axial':
            origin = fixed_image.GetOrigin()
            spacing = fixed_image.GetSpacing()
            axial_position = origin[2] + slice_index * spacing[2]
            
            overlay_uint8 = (overlay * 255).astype(np.uint8)
            
            from PIL import Image, ImageDraw, ImageFont
            img_pil = Image.fromarray(overlay_uint8)
            draw = ImageDraw.Draw(img_pil)
            
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()
            
            text = f"Axial Position: {axial_position:.2f} mm"
            
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            
            background = Image.new('RGBA', img_pil.size, (0, 0, 0, 0))
            bg_draw = ImageDraw.Draw(background)
            bg_draw.rectangle([(10, 10), (text_width + 30, text_height + 30)], 
                            fill=(0, 0, 0, 180))
            
            img_pil = img_pil.convert('RGBA')
            img_pil = Image.alpha_composite(img_pil, background)
            img_pil = img_pil.convert('RGB')
            
            draw = ImageDraw.Draw(img_pil)
            draw.text((20, 20), text, fill=(255, 255, 0), font=font)
            
            overlay = np.array(img_pil).astype(np.float32) / 255.0
        
        return overlay
        overlay = np.zeros((*fixed_normalized.shape, 3), dtype=np.float32)
        overlay[:, :, 0] = fixed_normalized * 0.7 + moving_normalized * 0.3
        overlay[:, :, 1] = fixed_normalized * 0.7
        overlay[:, :, 2] = fixed_normalized * 0.7
        
        overlay = np.clip(overlay, 0, 1)
        
        return overlay
    
    @staticmethod
    def create_checkerboard(
        fixed_image: sitk.Image,
        moving_image: sitk.Image,
        pattern_size: int = 5
    ) -> sitk.Image:
        if pattern_size < 1:
            raise ValueError(f"Pattern size must be at least 1, got {pattern_size}")
        
        checker = sitk.CheckerBoard(fixed_image, moving_image, [pattern_size] * 3)
        
        return checker
    
    @staticmethod
    def create_all_axial_overlays(
        fixed_image: sitk.Image,
        moving_image: sitk.Image,
        show_position: bool = True
    ) -> list[np.ndarray]:
        fixed_array = sitk.GetArrayFromImage(fixed_image)
        moving_array = sitk.GetArrayFromImage(moving_image)
        
        if fixed_array.shape != moving_array.shape:
            raise ValueError(
                f"Image dimensions must match. Fixed: {fixed_array.shape}, Moving: {moving_array.shape}"
            )
        
        num_slices = fixed_array.shape[0]
        
        overlays = []
        for slice_idx in range(num_slices):
            overlay = Visualizer.create_overlay(
                fixed_image,
                moving_image,
                slice_idx,
                axis='axial',
                show_position=show_position
            )
            overlays.append(overlay)
        
        return overlays
    
    @staticmethod
    def save_all_visualizations(
        images: list[np.ndarray],
        output_dir: str,
        base_name: str
    ) -> list[str]:
        import os
        
        if not images:
            raise ValueError("Images list cannot be empty")
        
        os.makedirs(output_dir, exist_ok=True)
        
        saved_paths = []
        for idx, image in enumerate(images):
            filename = f"{base_name}_slice_{idx:03d}.png"
            file_path = os.path.join(output_dir, filename)
            
            Visualizer.save_visualization(
                image,
                file_path,
                title=f"Slice {idx}"
            )
            
            saved_paths.append(file_path)
        
        return saved_paths
    
    @staticmethod
    def save_visualization(
        image: np.ndarray,
        file_path: str,
        title: str = "",
        cmap: str = 'gray'
    ) -> None:
        if image.ndim not in [2, 3]:
            raise ValueError(f"Image must be 2D or 3D, got shape {image.shape}")
        
        if image.ndim == 3 and image.shape[2] not in [3, 4]:
            raise ValueError(f"3D image must have 3 or 4 channels (RGB or RGBA), got {image.shape[2]}")
        
        plt.figure(figsize=(10, 10))
        
        if image.ndim == 2:
            plt.imshow(image, cmap=cmap)
        else:
            plt.imshow(image)
        
        if title:
            plt.title(title, fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        
        try:
            plt.savefig(file_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
            plt.close()
        except Exception as e:
            plt.close()
            raise IOError(f"Failed to save visualization to {file_path}: {str(e)}")
    
    @staticmethod
    def _normalize_image(image: np.ndarray) -> np.ndarray:
        img_min = np.min(image)
        img_max = np.max(image)
        
        if img_max - img_min < 1e-10:
            return np.zeros_like(image, dtype=np.float32)
        
        normalized = (image - img_min) / (img_max - img_min)
        return normalized.astype(np.float32)
