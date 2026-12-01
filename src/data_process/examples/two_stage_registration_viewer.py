"""
Two-stage registration slice viewer

Generate registered slice-by-slice comparison images for a specified patient using two-stage registration (global coarse registration + ROI local fine registration).
Suitable for scenarios requiring precise alignment of nodule regions.
"""

import sys
import os
import json
import numpy as np

# Add src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.visualizer import Visualizer
from src.image_loader import ImageLoader
from src.geometric_initializer import GeometricInitializer
from src.registration_engine import RegistrationEngine
from src.resampler import Resampler
from src.roi_extractor import ROIExtractor
import SimpleITK as sitk


def generate_patient_slices_two_stage(
    patient_id: str,
    ct_dir: str,
    pet_dir: str,
    output_base_dir: str,
    threshold_percentile: float = 99.0,
    min_region_size_mm3: float = 200.0,
    margin_mm: float = 20.0,
    axial_min: float = None,
    axial_max: float = None,
    z_axis_weight: float = 1.0,
    xy_axis_weight: float = 12.0,
    save_npy: bool = False,
    npy_output_dir: str = None,
    split: str = "train"
):
    """
    Generate slice-by-slice comparison images using two-stage registration for a specified patient
    
    Args:
        patient_id: Patient ID
        ct_dir: CT image directory path
        pet_dir: PET image directory path
        output_base_dir: Output base directory
        threshold_percentile: PET high uptake threshold percentile (default 85, top 15% high uptake voxels)
        min_region_size_mm3: Minimum region volume (mm3), filtering small regions
        margin_mm: ROI dilation margin (mm)
        axial_min: Minimum axial physical coordinate (mm), None for no limit
        axial_max: Maximum axial physical coordinate (mm), None for no limit
        z_axis_weight: Z-axis weight, >1 enhances Z-axis movement amplitude
        xy_axis_weight: XY-axis weight, >1 enhances XY-axis movement amplitude
        save_npy: Whether to save npy format data
        npy_output_dir: npy output directory (default: processed_data)
        split: Dataset split (train/validate/test)
    """
    print("=" * 70)
    print(f"Two-stage Registration - Patient {patient_id}")
    print("=" * 70)
    print()

    # Create patient-specific output directory
    patient_output_dir = os.path.join(output_base_dir, patient_id, "slices_two_stage")
    os.makedirs(patient_output_dir, exist_ok=True)
    
    print(f"Patient ID: {patient_id}")
    print(f"CT directory: {ct_dir}")
    print(f"PET directory: {pet_dir}")
    print(f"Output directory: {patient_output_dir}")
    print(f"ROI params: threshold percentile={threshold_percentile}%, min region={min_region_size_mm3}mm3, margin={margin_mm}mm")
    if axial_min is not None and axial_max is not None:
        print(f"Axial range: [{axial_min}, {axial_max}] mm")
    print()
    
    print("Step 1: Loading images...")
    loader = ImageLoader()
    
    try:
        ct_image = loader.load_dicom_series(ct_dir)
        ct_image = loader.convert_to_float32(ct_image)
        print(f"  CT image loaded, size: {ct_image.GetSize()}")
        
        pet_image = loader.load_dicom_series(pet_dir)
        pet_image = loader.convert_to_float32(pet_image)
        print(f"  PET image loaded, size: {pet_image.GetSize()}")
        
        pet_image_full = pet_image
        
        if axial_min is not None and axial_max is not None:
            print(f"  Cropping CT to axial range [{axial_min}, {axial_max}] mm...")
            ct_image = loader.crop_axial_range(ct_image, axial_min, axial_max)
            print(f"  CT cropped size: {ct_image.GetSize()}")
            
            print(f"  Cropping PET to axial range [{axial_min}, {axial_max}] mm...")
            pet_image = loader.crop_axial_range(pet_image, axial_min, axial_max)
            print(f"  PET cropped size: {pet_image.GetSize()}")
        else:
            pet_image_full = pet_image
        print()
    except Exception as e:
        print(f"  Failed to load images: {str(e)}")
        return
    
    print("Step 2: Extracting ROI from PET...")
    roi_extractor = ROIExtractor()
    
    try:
        temp_resampler = Resampler()
        pet_resampled_temp = temp_resampler.resample(
            moving_image=pet_image,
            transform=sitk.Euler3DTransform(),
            reference_image=ct_image
        )

        roi_mask = roi_extractor.extract_hot_regions(
            pet_image=pet_resampled_temp,
            threshold_percentile=threshold_percentile,
            min_region_size_mm3=min_region_size_mm3,
            margin_mm=margin_mm
        )
        
        roi_array = sitk.GetArrayFromImage(roi_mask)
        roi_coverage = (roi_array > 0).sum() / roi_array.size * 100
        print(f"  ROI extraction done, coverage: {roi_coverage:.1f}%")
        print()
    except Exception as e:
        print(f"  ROI extraction failed: {str(e)}")
        return
    
    print("Step 3: Performing two-stage registration...")
    
    try:
        initializer = GeometricInitializer()
        initial_transform = initializer.create_centering_transform(ct_image, pet_image)
        print(f"  Geometric initialization done")
        
        engine = RegistrationEngine()
        final_transform = engine.execute_two_stage(
            fixed_image=ct_image,
            moving_image=pet_image,
            roi_mask=roi_mask,
            initial_transform=initial_transform,
            stage1_iterations=100,
            stage2_iterations=200,
            stage2_sampling_percentage=0.05,
            z_axis_weight=z_axis_weight,
            xy_axis_weight=xy_axis_weight
        )
        
        stage1_metric, stage2_metric = engine.get_stage_metrics()
        print(f"  Stage 1 (global) done, metric: {stage1_metric:.6f}")
        print(f"  Stage 2 (ROI local) done, metric: {stage2_metric:.6f}")

        resampler = Resampler()
        registered_pet = resampler.resample(
            moving_image=pet_image_full,
            transform=final_transform,
            reference_image=ct_image
        )
        print(f"  Resampling done, registered PET size: {registered_pet.GetSize()}")
        print()
    except Exception as e:
        print(f"  Registration failed: {str(e)}")
        return
    
    print("Step 4: Generating all axial slice overlays...")
    
    visualizer = Visualizer()
    
    try:
        overlays = visualizer.create_all_axial_overlays(
            fixed_image=ct_image,
            moving_image=registered_pet,
            show_position=True
        )
        print(f"  Generated {len(overlays)} overlays")
        print()
    except Exception as e:
        print(f"  Overlay generation failed: {str(e)}")
        return
    
    print("Step 5: Saving all slices...")
    
    try:
        saved_paths = visualizer.save_all_visualizations(
            images=overlays,
            output_dir=patient_output_dir,
            base_name=f"{patient_id}_two_stage_overlay"
        )
        print(f"  Saved {len(saved_paths)} files")
        print()
    except Exception as e:
        print(f"  Saving failed: {str(e)}")
        return
    
    print("Step 6: Generating HTML viewer...")
    
    html_path = os.path.join(patient_output_dir, "viewer.html")
    generate_html_viewer(saved_paths, html_path, patient_id)
    
    print(f"  HTML viewer generated: {html_path}")
    print()
    
    if save_npy:
        print("Step 7: Saving npy format data...")
        
        if npy_output_dir is None:
            npy_output_dir = "processed_data"
        
        split_dir = os.path.join(npy_output_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        
        try:
            ct_array = sitk.GetArrayFromImage(ct_image)
            pet_array = sitk.GetArrayFromImage(registered_pet)
            
            origin = ct_image.GetOrigin()
            spacing = ct_image.GetSpacing()
            num_slices = ct_array.shape[0]
            positions = np.array([origin[2] + i * spacing[2] for i in range(num_slices)])
            
            ct_path = os.path.join(split_dir, f"{patient_id}_ct.npy")
            pet_path = os.path.join(split_dir, f"{patient_id}_pet.npy")
            pos_path = os.path.join(split_dir, f"{patient_id}_positions.npy")
            
            np.save(ct_path, ct_array)
            np.save(pet_path, pet_array)
            np.save(pos_path, positions)
            
            metadata = {
                "patient_id": patient_id,
                "shape": list(ct_array.shape),
                "ct_spacing": list(ct_image.GetSpacing()),
                "ct_origin": list(ct_image.GetOrigin()),
                "ct_direction": list(ct_image.GetDirection()),
                "axial_range": {
                    "min": float(axial_min) if axial_min is not None else None,
                    "max": float(axial_max) if axial_max is not None else None
                },
                "registration_params": {
                    "threshold_percentile": threshold_percentile,
                    "min_region_size_mm3": min_region_size_mm3,
                    "margin_mm": margin_mm,
                    "z_axis_weight": z_axis_weight,
                    "xy_axis_weight": xy_axis_weight
                },
                "split": split
            }
            
            metadata_path = os.path.join(split_dir, f"{patient_id}_metadata.json")
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            print(f"  CT data saved: {ct_path}")
            print(f"  PET data saved: {pet_path}")
            print(f"  Position info saved: {pos_path}")
            print(f"  Metadata saved: {metadata_path}")
            print()
        except Exception as e:
            print(f"  Saving npy data failed: {str(e)}")
    
    print("=" * 70)
    print(f"[Success] Patient {patient_id} two-stage registration visualization done!")
    print("=" * 70)
    print()
    print("View results:")
    print(f"  - Slice files directory: {patient_output_dir}")
    print(f"  - HTML viewer: {html_path}")
    if save_npy:
        print(f"  - Npy data directory: {os.path.join(npy_output_dir, split)}")


def generate_html_viewer(image_paths, html_path, patient_id):
    """Generate HTML viewer"""
    rel_paths = [os.path.basename(p) for p in image_paths]
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Patient {patient_id} - Two-stage Registration Slice Viewer</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{ text-align: center; color: #333; }}
        .patient-info {{ text-align: center; color: #666; margin-bottom: 20px; }}
        .viewer-container {{
            background-color: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .image-container {{ text-align: center; margin: 20px 0; }}
        #slice-image {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
        input[type="range"] {{ width: 100%; }}
        .info {{ text-align: center; font-size: 18px; margin: 10px 0; }}
        .buttons {{ text-align: center; margin: 20px 0; }}
        button {{
            padding: 10px 20px;
            margin: 0 5px;
            font-size: 16px;
            cursor: pointer;
            background-color: #4CAF50;
            color: white;
            border: none;
            border-radius: 4px;
        }}
        button:hover {{ background-color: #45a049; }}
    </style>
</head>
<body>
    <h1>Two-stage Registration Slice Viewer</h1>
    <div class="patient-info">Patient ID: {patient_id} | Registration: Global+ROI Local</div>
    <div class="viewer-container">
        <div class="info">
            <strong>Slice <span id="current-slice">1</span> / {len(rel_paths)}</strong>
        </div>
        <div class="image-container">
            <img id="slice-image" src="{rel_paths[0]}" alt="Slice image">
        </div>
        <div><input type="range" id="slice-slider" min="0" max="{len(rel_paths)-1}" value="0"></div>
        <div class="buttons">
            <button id="prev-btn">◀ Previous</button>
            <button id="play-btn">▶ Play</button>
            <button id="next-btn">Next ▶</button>
        </div>
    </div>
    <script>
        const imagePaths = {rel_paths};
        let currentIndex = 0, isPlaying = false, playInterval = null;
        const sliceImage = document.getElementById('slice-image');
        const sliceSlider = document.getElementById('slice-slider');
        const currentSliceSpan = document.getElementById('current-slice');
        
        function updateImage(index) {{
            currentIndex = index;
            sliceImage.src = imagePaths[index];
            sliceSlider.value = index;
            currentSliceSpan.textContent = index + 1;
        }}
        
        sliceSlider.addEventListener('input', e => updateImage(parseInt(e.target.value)));
        document.getElementById('prev-btn').addEventListener('click', () => currentIndex > 0 && updateImage(currentIndex - 1));
        document.getElementById('next-btn').addEventListener('click', () => currentIndex < imagePaths.length - 1 && updateImage(currentIndex + 1));
        document.getElementById('play-btn').addEventListener('click', function() {{
            if (isPlaying) {{
                clearInterval(playInterval);
                this.textContent = '▶ Play';
                isPlaying = false;
            }} else {{
                this.textContent = '⏸ Pause';
                isPlaying = true;
                playInterval = setInterval(() => updateImage((currentIndex + 1) % imagePaths.length), 200);
            }}
        }});
        document.addEventListener('keydown', e => {{
            if (e.key === 'ArrowLeft' && currentIndex > 0) updateImage(currentIndex - 1);
            else if (e.key === 'ArrowRight' && currentIndex < imagePaths.length - 1) updateImage(currentIndex + 1);
            else if (e.key === ' ') {{ e.preventDefault(); document.getElementById('play-btn').click(); }}
        }});
    </script>
</body>
</html>
"""
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate slice-by-slice comparison images using two-stage registration for a specified patient')
    parser.add_argument('--patient-id', type=str, required=True)
    parser.add_argument('--ct-dir', type=str, required=True)
    parser.add_argument('--pet-dir', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default='output/patient_slices')
    parser.add_argument('--threshold-percentile', type=float, default=99.0)
    parser.add_argument('--min-region-size', type=float, default=200.0)
    parser.add_argument('--margin', type=float, default=20.0)
    parser.add_argument('--axial-min', type=float, default=None)
    parser.add_argument('--axial-max', type=float, default=None)
    parser.add_argument('--z-axis-weight', type=float, default=1.0)
    parser.add_argument('--xy-axis-weight', type=float, default=12.0)
    parser.add_argument('--save-npy', action='store_true')
    parser.add_argument('--npy-output-dir', type=str, default='processed_data')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'validate', 'test'])
    
    args = parser.parse_args()
    
    generate_patient_slices_two_stage(
        patient_id=args.patient_id,
        ct_dir=args.ct_dir,
        pet_dir=args.pet_dir,
        output_base_dir=args.output_dir,
        threshold_percentile=args.threshold_percentile,
        min_region_size_mm3=args.min_region_size,
        margin_mm=args.margin,
        axial_min=args.axial_min,
        axial_max=args.axial_max,
        z_axis_weight=args.z_axis_weight,
        xy_axis_weight=args.xy_axis_weight,
        save_npy=args.save_npy,
        npy_output_dir=args.npy_output_dir,
        split=args.split
    )


if __name__ == "__main__":
    main()
