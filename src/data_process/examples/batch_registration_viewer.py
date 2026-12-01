"""
Batch two-stage registration slice viewer

Batch process all patients from the data/origin directory, using slice ranges from json/scope.json.
"""

import sys
import os
import json

# Add src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from examples.two_stage_registration_viewer import generate_patient_slices_two_stage


def batch_process(
    data_dir: str = "data/origin",
    scope_file: str = "json/scope.json",
    output_dir: str = "output/patient_slices",
    ct_subdir: str = "1.25mm Lung",
    pet_subdir: str = "PET Whole Body",
    save_npy: bool = False,
    npy_output_dir: str = "processed_data",
    split: str = "train"
):
    """
    Batch process all patient data
    
    Args:
        data_dir: Patient data root directory
        scope_file: Slice range JSON file path
        output_dir: Output directory
        ct_subdir: CT subdirectory name
        pet_subdir: PET subdirectory name
        save_npy: Whether to save npy format data
        npy_output_dir: npy output directory
        split: Dataset split (train/validate/test)
    """
    # Load slice range configuration
    with open(scope_file, 'r', encoding='utf-8') as f:
        scope_config = json.load(f)
    
    print("=" * 70)
    print("Batch Two-Stage Registration Processing")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Scope config: {scope_file}")
    print(f"Output directory: {output_dir}")
    if save_npy:
        print(f"Npy output directory: {npy_output_dir}/{split}")
    print(f"Total {len(scope_config)} patient configs")
    print()
    
    # Get all patient directories in data_dir
    patient_dirs = [d for d in os.listdir(data_dir) 
                    if os.path.isdir(os.path.join(data_dir, d))]
    
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    for patient_id in sorted(patient_dirs):
        print("-" * 70)
        
        if patient_id not in scope_config:
            print(f"[Skip] {patient_id}: not found in scope.json")
            skip_count += 1
            continue
        
        scope = scope_config[patient_id]
        axial_min = scope.get("start")
        axial_max = scope.get("end")
        
        if axial_min is None or axial_max is None:
            print(f"[Skip] {patient_id}: incomplete slice range config")
            skip_count += 1
            continue
        
        ct_dir = os.path.join(data_dir, patient_id, ct_subdir)
        pet_dir = os.path.join(data_dir, patient_id, pet_subdir)
        
        if not os.path.exists(ct_dir):
            print(f"[Skip] {patient_id}: CT directory not found ({ct_dir})")
            skip_count += 1
            continue
        
        if not os.path.exists(pet_dir):
            print(f"[Skip] {patient_id}: PET directory not found ({pet_dir})")
            skip_count += 1
            continue
        
        print(f"[Process] {patient_id}: axial range [{axial_min}, {axial_max}] mm")
        
        try:
            generate_patient_slices_two_stage(
                patient_id=patient_id,
                ct_dir=ct_dir,
                pet_dir=pet_dir,
                output_base_dir=output_dir,
                axial_min=axial_min,
                axial_max=axial_max,
                save_npy=save_npy,
                npy_output_dir=npy_output_dir,
                split=split
            )
            success_count += 1
            print(f"[Success] {patient_id}")
        except Exception as e:
            fail_count += 1
            print(f"[Failed] {patient_id}: {str(e)}")
    
    print()
    print("=" * 70)
    print("Batch processing complete")
    print("=" * 70)
    print(f"Success: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Skipped: {skip_count}")
    print(f"Total: {success_count + fail_count + skip_count}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Batch process two-stage registration visualization for all patients')
    parser.add_argument('--data-dir', type=str, default='data/origin')
    parser.add_argument('--scope-file', type=str, default='json/scope.json')
    parser.add_argument('--output-dir', type=str, default='output/patient_slices')
    parser.add_argument('--ct-subdir', type=str, default='1.25mm Lung')
    parser.add_argument('--pet-subdir', type=str, default='PET Whole Body')
    parser.add_argument('--save-npy', action='store_true')
    parser.add_argument('--npy-output-dir', type=str, default='processed_data')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'validate', 'test'])
    
    args = parser.parse_args()
    
    batch_process(
        data_dir=args.data_dir,
        scope_file=args.scope_file,
        output_dir=args.output_dir,
        ct_subdir=args.ct_subdir,
        pet_subdir=args.pet_subdir,
        save_npy=args.save_npy,
        npy_output_dir=args.npy_output_dir,
        split=args.split
    )


if __name__ == "__main__":
    main()
