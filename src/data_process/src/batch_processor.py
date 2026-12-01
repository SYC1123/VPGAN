# Batch processing module: Batch process multiple CT-PET image pairs

import os
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import SimpleITK as sitk

from .data_models import ImagePair, RegistrationResult, RegistrationConfig
from .image_loader import ImageLoader
from .geometric_initializer import GeometricInitializer
from .registration_engine import RegistrationEngine
from .resampler import Resampler
from .result_saver import ResultSaver


class BatchProcessor:
    
    def __init__(self, input_dir: str, output_dir: str):
        if not os.path.exists(input_dir):
            raise ValueError(f"Input directory does not exist: {input_dir}")
        
        if not os.path.isdir(input_dir):
            raise ValueError(f"Input path is not a directory: {input_dir}")
        
        self.input_dir = input_dir
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.image_loader = ImageLoader()
        self.geometric_initializer = GeometricInitializer()
        self.result_saver = ResultSaver()
    
    def find_image_pairs(self) -> List[ImagePair]:
        image_pairs = []
        
        for patient_dir in os.listdir(self.input_dir):
            patient_path = os.path.join(self.input_dir, patient_dir)
            
            if not os.path.isdir(patient_path):
                continue
            
            ct_dir = os.path.join(patient_path, 'ct')
            pet_dir = os.path.join(patient_path, 'pet')
            
            if os.path.isdir(ct_dir) and os.path.isdir(pet_dir):
                ct_files = self._find_image_files(ct_dir)
                pet_files = self._find_image_files(pet_dir)
                
                if ct_files and pet_files:
                    image_pairs.append(ImagePair(
                        ct_path=ct_files[0],
                        pet_path=pet_files[0],
                        patient_id=patient_dir
                    ))
        
        if not image_pairs:
            image_pairs = self._find_pairs_by_filename()
        
        return image_pairs
    
    def _find_image_files(self, directory: str) -> List[str]:
        image_extensions = ['.nii', '.nii.gz', '.npy']
        image_files = []
        
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if os.path.isfile(file_path):
                if any(file.endswith(ext) for ext in image_extensions):
                    image_files.append(file_path)
        
        if not image_files and self._is_dicom_directory(directory):
            image_files.append(directory)
        
        return image_files
    
    def _is_dicom_directory(self, directory: str) -> bool:
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if os.path.isfile(file_path):
                if file.endswith('.dcm') or file.endswith('.DCM'):
                    return True
                try:
                    reader = sitk.ImageFileReader()
                    reader.SetFileName(file_path)
                    reader.ReadImageInformation()
                    return True
                except:
                    continue
        return False
    
    def _find_pairs_by_filename(self) -> List[ImagePair]:
        image_pairs = []
        files = os.listdir(self.input_dir)
        
        ct_files = {}
        pet_files = {}
        
        for file in files:
            file_path = os.path.join(self.input_dir, file)
            if not os.path.isfile(file_path):
                continue
            
            file_lower = file.lower()
            
            if 'ct' in file_lower and not 'pet' in file_lower:
                patient_id = self._extract_patient_id(file, 'ct')
                ct_files[patient_id] = file_path
            
            elif 'pet' in file_lower:
                patient_id = self._extract_patient_id(file, 'pet')
                pet_files[patient_id] = file_path
        
        for patient_id in ct_files:
            if patient_id in pet_files:
                image_pairs.append(ImagePair(
                    ct_path=ct_files[patient_id],
                    pet_path=pet_files[patient_id],
                    patient_id=patient_id
                ))
        
        return image_pairs
    
    def _extract_patient_id(self, filename: str, modality: str) -> str:
        name = filename
        for ext in ['.nii.gz', '.nii', '.npy']:
            if name.endswith(ext):
                name = name[:-len(ext)]
                break
        
        name_lower = name.lower()
        modality_lower = modality.lower()
        
        if name_lower.endswith('_' + modality_lower):
            name = name[:-len('_' + modality_lower)]
        elif name_lower.endswith(modality_lower):
            name = name[:-len(modality_lower)]
        
        return name
    
    def process_all(
        self,
        config: Optional[RegistrationConfig] = None
    ) -> Dict[str, RegistrationResult]:
        if config is None:
            config = RegistrationConfig()
        
        image_pairs = self.find_image_pairs()
        
        results = {}
        
        for pair in image_pairs:
            patient_id = pair.patient_id or f"pair_{len(results)}"
            
            try:
                result = self._process_single_pair(pair, config)
                results[patient_id] = result
                
                if result.success:
                    self._save_results(pair, result, patient_id)
                
            except Exception as e:
                error_result = RegistrationResult(
                    transform=sitk.Euler3DTransform(),
                    final_metric_value=0.0,
                    registered_image=sitk.Image(),
                    success=False,
                    error_message=str(e)
                )
                results[patient_id] = error_result
        
        return results
    
    def _process_single_pair(
        self,
        pair: ImagePair,
        config: RegistrationConfig
    ) -> RegistrationResult:
        if os.path.isdir(pair.ct_path):
            ct_image = self.image_loader.load_dicom_series(pair.ct_path)
        else:
            ct_image = sitk.ReadImage(pair.ct_path)
        
        if os.path.isdir(pair.pet_path):
            pet_image = self.image_loader.load_dicom_series(pair.pet_path)
        else:
            pet_image = sitk.ReadImage(pair.pet_path)
        
        ct_image = self.image_loader.convert_to_float32(ct_image)
        pet_image = self.image_loader.convert_to_float32(pet_image)
        
        initial_transform = self.geometric_initializer.create_centering_transform(
            ct_image, pet_image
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
        
        final_transform = engine.execute(ct_image, pet_image)
        metric_value = engine.get_metric_value()
        
        resampler = Resampler()
        registered_image = resampler.resample(
            pet_image,
            final_transform,
            ct_image,
            interpolator=config.interpolator,
            default_pixel_value=config.default_pixel_value
        )
        
        result = RegistrationResult(
            transform=final_transform,
            final_metric_value=metric_value,
            registered_image=registered_image,
            success=True,
            error_message=None
        )
        
        return result
    
    def _save_results(
        self,
        pair: ImagePair,
        result: RegistrationResult,
        patient_id: str
    ) -> None:
        patient_output_dir = os.path.join(self.output_dir, patient_id)
        os.makedirs(patient_output_dir, exist_ok=True)
        
        registered_image_path = os.path.join(
            patient_output_dir,
            f"{patient_id}_registered_pet.nii.gz"
        )
        self.result_saver.save_image(result.registered_image, registered_image_path)
        
        transform_path = os.path.join(
            patient_output_dir,
            f"{patient_id}_transform.tfm"
        )
        self.result_saver.save_transform(result.transform, transform_path)
    
    def generate_report(self, results: Dict[str, RegistrationResult]) -> str:
        total = len(results)
        success_count = sum(1 for r in results.values() if r.success)
        failure_count = total - success_count
        
        report_lines = [
            "=" * 60,
            "CT-PET Batch Registration Processing Report",
            "=" * 60,
            "",
            f"Total processed: {total}",
            f"Success count: {success_count}",
            f"Failure count: {failure_count}",
            f"Success rate: {success_count/total*100:.1f}%" if total > 0 else "Success rate: N/A",
            "",
            "-" * 60,
            "Detailed Results:",
            "-" * 60,
            ""
        ]
        
        for patient_id, result in results.items():
            if result.success:
                report_lines.append(
                    f"✓ {patient_id}: Success (Mutual Information: {result.final_metric_value:.4f})"
                )
            else:
                error_msg = result.error_message or "Unknown error"
                report_lines.append(
                    f"✗ {patient_id}: Failed ({error_msg})"
                )
        
        report_lines.extend([
            "",
            "=" * 60,
            "Report End",
            "=" * 60
        ])
        
        return "\n".join(report_lines)
