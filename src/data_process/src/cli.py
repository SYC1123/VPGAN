# CLI module: Provide a command-line tool for CT-PET rigid registration

import argparse
import sys
from pathlib import Path
from typing import Optional

from .registration_workflow import register_ct_pet
from .batch_processor import BatchProcessor
from .result_saver import ResultSaver
from .visualizer import Visualizer
from .data_models import RegistrationConfig


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='ct-pet-registration',
        description='CT-PET medical image rigid registration tool - spatial alignment between CT and PET images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage Examples:

  python -m src.cli single --ct data/patient1/ct --pet data/patient1/pet --output output/patient1

  python -m src.cli single --ct data/ct.npy --pet data/pet.npy --output output \\
      --ct-spacing 1.0 1.0 2.0 --ct-origin 0 0 0 \\
      --pet-spacing 2.0 2.0 2.0 --pet-origin 0 0 0

  python -m src.cli batch --input data/patients --output output/batch_results

  python -m src.cli single --ct data/ct --pet data/pet --output output \\
      --learning-rate 0.5 --iterations 300 --sampling 0.02

  python -m src.cli single --ct data/ct --pet data/pet --output output --visualize
        """
    )
    
    subparsers = parser.add_subparsers(
        dest='mode',
        required=True
    )
    
    single_parser = subparsers.add_parser(
        'single',
        description='Perform rigid registration on a single CT-PET image pair'
    )
    
    single_parser.add_argument(
        '--ct',
        type=str,
        required=True
    )
    
    single_parser.add_argument(
        '--pet',
        type=str,
        required=True
    )
    
    single_parser.add_argument(
        '--output',
        type=str,
        required=True
    )
    
    single_parser.add_argument(
        '--ct-spacing',
        type=float,
        nargs=3,
        metavar=('X', 'Y', 'Z')
    )
    
    single_parser.add_argument(
        '--ct-origin',
        type=float,
        nargs=3,
        metavar=('X', 'Y', 'Z')
    )
    
    single_parser.add_argument(
        '--pet-spacing',
        type=float,
        nargs=3,
        metavar=('X', 'Y', 'Z')
    )
    
    single_parser.add_argument(
        '--pet-origin',
        type=float,
        nargs=3,
        metavar=('X', 'Y', 'Z')
    )
    
    single_parser.add_argument(
        '--learning-rate',
        type=float,
        default=1.0
    )
    
    single_parser.add_argument(
        '--iterations',
        type=int,
        default=200
    )
    
    single_parser.add_argument(
        '--sampling',
        type=float,
        default=0.01
    )
    
    single_parser.add_argument(
        '--histogram-bins',
        type=int,
        default=50
    )
    
    single_parser.add_argument(
        '--visualize',
        action='store_true'
    )
    
    single_parser.add_argument(
        '--slice-index',
        type=int
    )
    
    single_parser.add_argument(
        '--axis',
        type=str,
        choices=['axial', 'coronal', 'sagittal'],
        default='axial'
    )
    
    batch_parser = subparsers.add_parser(
        'batch',
        description='Automatically identify and batch process multiple CT-PET image pairs'
    )
    
    batch_parser.add_argument(
        '--input',
        type=str,
        required=True
    )
    
    batch_parser.add_argument(
        '--output',
        type=str,
        required=True
    )
    
    batch_parser.add_argument(
        '--learning-rate',
        type=float,
        default=1.0
    )
    
    batch_parser.add_argument(
        '--iterations',
        type=int,
        default=200
    )
    
    batch_parser.add_argument(
        '--sampling',
        type=float,
        default=0.01
    )
    
    batch_parser.add_argument(
        '--histogram-bins',
        type=int,
        default=50
    )
    
    batch_parser.add_argument(
        '--visualize',
        action='store_true'
    )
    
    return parser


def run_single_registration(args: argparse.Namespace) -> int:
    print("=" * 60)
    print("CT-PET Rigid Registration - Single Mode")
    print("=" * 60)
    print(f"CT image path: {args.ct}")
    print(f"PET image path: {args.pet}")
    print(f"Output directory: {args.output}")
    print()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config = RegistrationConfig(
        learning_rate=args.learning_rate,
        num_iterations=args.iterations,
        sampling_percentage=args.sampling,
        histogram_bins=args.histogram_bins
    )
    
    print("Registration parameters:")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Iterations: {config.num_iterations}")
    print(f"  Sampling percentage: {config.sampling_percentage}")
    print(f"  Histogram bins: {config.histogram_bins}")
    print()
    
    ct_spacing = tuple(args.ct_spacing) if args.ct_spacing else None
    ct_origin = tuple(args.ct_origin) if args.ct_origin else None
    pet_spacing = tuple(args.pet_spacing) if args.pet_spacing else None
    pet_origin = tuple(args.pet_origin) if args.pet_origin else None
    
    print("Starting registration...")
    result = register_ct_pet(
        ct_path=args.ct,
        pet_path=args.pet,
        config=config,
        ct_spacing=ct_spacing,
        ct_origin=ct_origin,
        pet_spacing=pet_spacing,
        pet_origin=pet_origin
    )
    
    if not result.success:
        print(f"\n[Error] Registration failed: {result.error_message}")
        return 1
    
    print(f"[Success] Registration complete! Final metric: {result.final_metric_value:.6f}")
    print()
    
    print("Saving registration results...")
    saver = ResultSaver()
    
    registered_image_path = output_dir / "registered_pet.nii.gz"
    saver.save_image(result.registered_image, str(registered_image_path))
    print(f"  Registered image: {registered_image_path}")
    
    transform_path = output_dir / "transform.tfm"
    saver.save_transform(result.transform, str(transform_path))
    print(f"  Transform params: {transform_path}")
    print()
    
    if args.visualize:
        print("Generating visualizations...")
        visualizer = Visualizer()
        
        from .image_loader import ImageLoader
        loader = ImageLoader()
        if args.ct.endswith('.npy'):
            ct_image = loader.load_npy_image(args.ct, ct_spacing, ct_origin)
        else:
            ct_image = loader.load_dicom_series(args.ct)
        fixed_image = loader.convert_to_float32(ct_image)
        
        slice_index = args.slice_index
        if slice_index is None:
            size = fixed_image.GetSize()
            if args.axis == 'axial':
                slice_index = size[2] // 2
            elif args.axis == 'coronal':
                slice_index = size[1] // 2
            else:
                slice_index = size[0] // 2
        
        overlay_path = output_dir / f"overlay_{args.axis}.png"
        overlay_image = visualizer.create_overlay(
            fixed_image,
            result.registered_image,
            slice_index,
            args.axis
        )
        visualizer.save_visualization(overlay_image, str(overlay_path))
        print(f"  Overlay: {overlay_path}")
        
        checkerboard_path = output_dir / "checkerboard.nii.gz"
        checkerboard_image = visualizer.create_checkerboard(
            fixed_image,
            result.registered_image,
            pattern_size=5
        )
        saver.save_image(checkerboard_image, str(checkerboard_path))
        print(f"  Checkerboard: {checkerboard_path}")
        print()
    
    print("=" * 60)
    print("[Success] Single registration complete!")
    print("=" * 60)
    
    return 0


def run_batch_registration(args: argparse.Namespace) -> int:
    print("=" * 60)
    print("CT-PET Rigid Registration - Batch Mode")
    print("=" * 60)
    print(f"Input directory: {args.input}")
    print(f"Output directory: {args.output}")
    print()
    
    config = RegistrationConfig(
        learning_rate=args.learning_rate,
        num_iterations=args.iterations,
        sampling_percentage=args.sampling,
        histogram_bins=args.histogram_bins
    )
    
    print("Registration parameters:")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Iterations: {config.num_iterations}")
    print(f"  Sampling percentage: {config.sampling_percentage}")
    print(f"  Histogram bins: {config.histogram_bins}")
    print()
    
    processor = BatchProcessor(args.input, args.output)
    
    print("Starting batch registration...")
    results = processor.process_all(
        config=config,
        save_visualizations=args.visualize
    )
    
    print()
    print("=" * 60)
    print("Batch Registration Report")
    print("=" * 60)
    report = processor.generate_report(results)
    print(report)
    
    report_path = Path(args.output) / "batch_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")
    
    success_count = sum(1 for r in results.values() if r.success)
    total_count = len(results)
    
    print()
    print("=" * 60)
    if success_count == total_count:
        print(f"[Success] Batch registration complete! All {total_count} groups registered successfully")
        return 0
    else:
        print(f"[Warning] Batch registration complete, but some failed")
        print(f"  Success: {success_count}/{total_count}")
        print(f"  Failed: {total_count - success_count}/{total_count}")
        return 1


def main() -> int:
    parser = create_parser()
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'single':
            return run_single_registration(args)
        elif args.mode == 'batch':
            return run_batch_registration(args)
        else:
            parser.print_help()
            return 1
    except KeyboardInterrupt:
        print("\n\nOperation cancelled")
        return 1
    except Exception as e:
        print(f"\n[Error] {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
