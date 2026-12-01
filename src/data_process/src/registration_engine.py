# Registration engine for CT-PET rigid registration using mutual information

import SimpleITK as sitk
from typing import Optional


class RegistrationEngine:
    
    def __init__(self):
        self.registration_method = sitk.ImageRegistrationMethod()
        self._final_metric_value: Optional[float] = None
        self._z_axis_weight: float = 1.0
        self._stage1_metric_value: Optional[float] = None
        self._stage2_metric_value: Optional[float] = None
        
    def setup_metric(self, sampling_percentage: float = 0.01,
                    histogram_bins: int = 50,
                    use_stratified_sampling: bool = True) -> None:
        self.registration_method.SetMetricAsMattesMutualInformation(
            numberOfHistogramBins=histogram_bins
        )
        
        if use_stratified_sampling:
            self.registration_method.SetMetricSamplingStrategy(
                sitk.ImageRegistrationMethod.REGULAR
            )
        else:
            self.registration_method.SetMetricSamplingStrategy(
                sitk.ImageRegistrationMethod.RANDOM
            )
        
        self.registration_method.SetMetricSamplingPercentage(sampling_percentage)
        
    def setup_optimizer(self, learning_rate: float = 1.0, 
                       num_iterations: int = 200,
                       z_axis_weight: float = 1.5) -> None:
        self.registration_method.SetOptimizerAsGradientDescent(
            learningRate=learning_rate,
            numberOfIterations=num_iterations
        )
        
        self.registration_method.SetOptimizerScalesFromPhysicalShift()
        
        self._z_axis_weight = z_axis_weight
        
    def setup_transform(self, initial_transform: sitk.Euler3DTransform) -> None:
        self.registration_method.SetInitialTransform(initial_transform, inPlace=False)
        
    def execute(self, fixed_image: sitk.Image, 
                moving_image: sitk.Image) -> sitk.Transform:
        self.registration_method.SetInterpolator(sitk.sitkLinear)
        
        if self._z_axis_weight != 1.0:
            try:
                scales = list(self.registration_method.GetOptimizerScales())
                if len(scales) >= 6:
                    scales[5] = scales[5] / self._z_axis_weight
                    scales[2] = scales[2] / self._z_axis_weight
                    self.registration_method.SetOptimizerScales(scales)
            except Exception:
                pass
        
        try:
            final_transform = self.registration_method.Execute(
                fixed_image, 
                moving_image
            )
            
            self._final_metric_value = self.registration_method.GetMetricValue()
            
            return final_transform
            
        except Exception as e:
            raise RuntimeError(f"Registration failed: {str(e)}") from e
    
    def get_metric_value(self) -> float:
        if self._final_metric_value is None:
            raise ValueError("No metric value available. Call execute() first.")
        return self._final_metric_value

    def execute_two_stage(
        self,
        fixed_image: sitk.Image,
        moving_image: sitk.Image,
        roi_mask: sitk.Image,
        initial_transform: sitk.Euler3DTransform,
        stage1_iterations: int = 100,
        stage2_iterations: int = 200,
        stage2_sampling_percentage: float = 0.05,
        z_axis_weight: float = 1.0,
        xy_axis_weight: float = 1.0
    ) -> sitk.Transform:
        stage1_method = sitk.ImageRegistrationMethod()
        
        stage1_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        stage1_method.SetMetricSamplingStrategy(sitk.ImageRegistrationMethod.REGULAR)
        stage1_method.SetMetricSamplingPercentage(0.01)
        
        stage1_method.SetOptimizerAsGradientDescent(
            learningRate=1.0,
            numberOfIterations=stage1_iterations
        )
        stage1_method.SetOptimizerScalesFromPhysicalShift()
        
        stage1_method.SetInitialTransform(initial_transform, inPlace=False)
        stage1_method.SetInterpolator(sitk.sitkLinear)
        
        stage1_method.SetOptimizerScales([1000.0, 1000.0, 1000.0, 1.0/xy_axis_weight, 1.0/xy_axis_weight, 1.0/z_axis_weight])

        try:
            stage1_transform = stage1_method.Execute(fixed_image, moving_image)
            self._stage1_metric_value = stage1_method.GetMetricValue()
        except Exception as e:
            raise RuntimeError(f"Stage 1 registration failed: {str(e)}") from e
        
        stage2_method = sitk.ImageRegistrationMethod()
        
        stage2_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        stage2_method.SetMetricSamplingStrategy(sitk.ImageRegistrationMethod.REGULAR)
        stage2_method.SetMetricSamplingPercentage(stage2_sampling_percentage)
        
        stage2_method.SetMetricFixedMask(roi_mask)
        
        stage2_method.SetOptimizerAsGradientDescent(
            learningRate=0.5,
            numberOfIterations=stage2_iterations
        )
        stage2_method.SetOptimizerScalesFromPhysicalShift()
        
        stage2_method.SetInitialTransform(stage1_transform, inPlace=False)
        stage2_method.SetInterpolator(sitk.sitkLinear)
        
        scales = [1000.0, 1000.0, 1000.0, 1.0/xy_axis_weight, 1.0/xy_axis_weight, 1.0/z_axis_weight]
        stage2_method.SetOptimizerScales(scales)
        
        try:
            final_transform = stage2_method.Execute(fixed_image, moving_image)
            self._stage2_metric_value = stage2_method.GetMetricValue()
            self._final_metric_value = self._stage2_metric_value
        except Exception as e:
            raise RuntimeError(f"Stage 2 registration failed: {str(e)}") from e
        
        return final_transform

    def get_stage_metrics(self) -> tuple:
        return (self._stage1_metric_value, self._stage2_metric_value)
