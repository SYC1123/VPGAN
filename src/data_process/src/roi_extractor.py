# ROI extractor module: Automatically detect high-uptake regions (suspected nodules) from PET images

import SimpleITK as sitk
import numpy as np
from typing import Tuple, Optional


class ROIExtractor:
    
    def extract_hot_regions(
        self,
        pet_image: sitk.Image,
        threshold_percentile: float = 90.0,
        min_region_size_mm3: float = 100.0,
        margin_mm: float = 30.0
    ) -> sitk.Image:
        pet_array = sitk.GetArrayFromImage(pet_image)
        
        foreground = pet_array[pet_array > 0]
        if len(foreground) == 0:
            return self._create_full_mask(pet_image)
        
        threshold = np.percentile(foreground, threshold_percentile)
        
        binary = sitk.BinaryThreshold(
            pet_image,
            lowerThreshold=float(threshold),
            upperThreshold=float(pet_array.max()) + 1.0,
            insideValue=1,
            outsideValue=0
        )
        binary = sitk.Cast(binary, sitk.sitkUInt8)

        spacing = pet_image.GetSpacing()
        voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
        min_voxels = int(min_region_size_mm3 / voxel_volume_mm3)
        
        labeled = sitk.ConnectedComponent(binary)
        
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(labeled)
        
        labels_to_keep = []
        for label in stats.GetLabels():
            if stats.GetNumberOfPixels(label) >= min_voxels:
                labels_to_keep.append(label)
        
        if not labels_to_keep:
            return self._create_full_mask(pet_image)
        
        filtered_mask = sitk.Image(pet_image.GetSize(), sitk.sitkUInt8)
        filtered_mask.CopyInformation(pet_image)
        
        for label in labels_to_keep:
            region = sitk.BinaryThreshold(labeled, label, label, 1, 0)
            filtered_mask = sitk.Or(filtered_mask, sitk.Cast(region, sitk.sitkUInt8))

        dilate_radius = [int(margin_mm / s) for s in spacing]
        dilate_radius = [max(1, r) for r in dilate_radius]
        
        dilated_mask = sitk.BinaryDilate(
            filtered_mask,
            kernelRadius=dilate_radius,
            kernelType=sitk.sitkBall
        )
        
        return dilated_mask
    
    def extract_bounding_box(
        self,
        mask: sitk.Image,
        margin_mm: float = 10.0
    ) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        stats = sitk.LabelShapeStatisticsImageFilter()
        stats.Execute(mask)
        
        if not stats.GetLabels():
            return (0, 0, 0), mask.GetSize()

        bbox = stats.GetBoundingBox(1)
        
        start = list(bbox[:3])
        size = list(bbox[3:])
        
        spacing = mask.GetSpacing()
        margin_voxels = [int(margin_mm / s) for s in spacing]
        
        image_size = mask.GetSize()
        for i in range(3):
            start[i] = max(0, start[i] - margin_voxels[i])
            end = min(image_size[i], bbox[i] + bbox[i+3] + margin_voxels[i])
            size[i] = end - start[i]
        
        return tuple(start), tuple(size)
    
    def _create_full_mask(self, reference_image: sitk.Image) -> sitk.Image:
        mask = sitk.Image(reference_image.GetSize(), sitk.sitkUInt8)
        mask.CopyInformation(reference_image)
        mask = mask + 1
        return mask
    
    def create_roi_mask_from_ct(
        self,
        ct_image: sitk.Image,
        center_physical: Tuple[float, float, float],
        radius_mm: Tuple[float, float, float] = (50.0, 50.0, 50.0)
    ) -> sitk.Image:
        size = ct_image.GetSize()
        spacing = ct_image.GetSpacing()
        origin = ct_image.GetOrigin()

        mask_array = np.zeros((size[2], size[1], size[0]), dtype=np.uint8)
        
        center_index = [
            int((center_physical[i] - origin[i]) / spacing[i])
            for i in range(3)
        ]
        
        radius_voxels = [radius_mm[i] / spacing[i] for i in range(3)]
        
        for z in range(size[2]):
            for y in range(size[1]):
                for x in range(size[0]):
                    dx = (x - center_index[0]) / radius_voxels[0] if radius_voxels[0] > 0 else 0
                    dy = (y - center_index[1]) / radius_voxels[1] if radius_voxels[1] > 0 else 0
                    dz = (z - center_index[2]) / radius_voxels[2] if radius_voxels[2] > 0 else 0
                    
                    if dx*dx + dy*dy + dz*dz <= 1.0:
                        mask_array[z, y, x] = 1
        
        mask = sitk.GetImageFromArray(mask_array)
        mask.CopyInformation(ct_image)
        
        return mask
