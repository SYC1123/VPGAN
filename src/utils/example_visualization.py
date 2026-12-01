"""
Training visualization example - Demonstrates how to use visualization tools to monitor models learning during training
"""

import torch
from pathlib import Path

from src.models.advanced_models import DecoupledGenerator
from training_visualizer import TrainingVisualizer, FeatureExtractor


def example_single_visualization():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DecoupledGenerator(
        in_channels=1,
        out_channels=1,
        features=64,
        use_attention=True,
        fusion_resolution=64,
        dilation_rates=[2, 4, 8],
        blur_sigma=5.0,
        high_suv_threshold=0.3,
        use_deep_supervision=True,
        use_mask=True
    ).to(device)
    
    feature_extractor = FeatureExtractor(model)
    
    visualizer = TrainingVisualizer(
        output_dir='./example_output',
        save_frequency=1,
        max_samples_per_epoch=10
    )
    
    batch_size = 2
    ct = torch.randn(batch_size, 1, 256, 256).to(device)
    pet_real = torch.randn(batch_size, 1, 256, 256).to(device)
    
    model.train()
    final_pet, pred_A, pred_B = model(ct, pet_real)
    
    target_A, target_B, high_suv_mask = model.generate_pseudo_labels(pet_real)
    
    anatomy_features, lesion_features, fused_features = feature_extractor.get_features()
    
    visualizer.visualize_all(
        ct=ct,
        pet_real=pet_real,
        pet_fake=final_pet,
        target_A=target_A,
        target_B=target_B,
        pred_A=pred_A,
        pred_B=pred_B,
        anatomy_features=anatomy_features,
        lesion_features=lesion_features,
        fused_features=fused_features,
        epoch=1,
        batch_idx=0
    )
    
    print("\nVisualization done!")
    print(f"Output dir: {Path('./example_output').absolute()}")
    print("\nGenerated files:")
    print("  1. target_A/      - Anatomy base pseudo-labels")
    print("  2. target_B/      - Lesion mask pseudo-labels")
    print("  3. pred_A/        - Anatomy branch output heatmaps")
    print("  4. pred_B/        - Lesion branch hotspot maps")
    print("  5. fusion_features/ - Fusion feature maps")
    print("  6. high_freq_edges/ - High-frequency edge features")
    print("  7. comparison/    - Comprehensive comparison")


def example_training_integration():
    print("Training integration example")
    
    print("""
Usage in training script:

Method 1: Command line args
--------------------------
python train.py \\
    --train_dir ./data_process/processed_data/train \\
    --val_dir ./data_process/processed_data/validate \\
    --output_dir ./experiments/decoupled_v1 \\
    --use_decoupled_generator \\
    --use_visualization \\
    --vis_save_frequency 100 \\
    --vis_max_samples 5

Method 2: Manual integration in code
------------------------------------
from training_visualizer import TrainingVisualizer, FeatureExtractor

visualizer = TrainingVisualizer(
    output_dir='./visualization',
    save_frequency=100,
    max_samples_per_epoch=5
)

feature_extractor = FeatureExtractor(models)

for epoch in range(num_epochs):
    visualizer.reset_epoch_counter()
    
    for batch_idx, batch in enumerate(train_loader):
        final_pet, pred_A, pred_B = models(ct, pet_real)
        target_A, target_B, _ = models.generate_pseudo_labels(pet_real)
        
        anatomy_feat, lesion_feat, fused_feat = feature_extractor.get_features()
        
        visualizer.visualize_all(
            ct=ct,
            pet_real=pet_real,
            pet_fake=final_pet,
            target_A=target_A,
            target_B=target_B,
            pred_A=pred_A,
            pred_B=pred_B,
            anatomy_features=anatomy_feat,
            lesion_features=lesion_feat,
            fused_features=fused_feat,
            epoch=epoch,
            batch_idx=batch_idx
        )
        
        feature_extractor.clear()
""")


def explanation_of_outputs():
    print("Visualization output description")
    
    print("""
1. Target A (Anatomy Base)
   - Path: visualization/target_A/
   - Description: Real PET after Gaussian blur
   - Characteristics: Low-frequency anatomy info

2. Target B (Lesion Mask)
   - Path: visualization/target_B/
   - Description: High-frequency residual with high-SUV mask
   - Characteristics: Highlights lesion regions

3. pred_A (Anatomy Branch Output)
   - Path: visualization/pred_A/
   - Description: Anatomy branch learned features

4. pred_B (Lesion Branch Output)
   - Path: visualization/pred_B/
   - Description: Lesion branch learned features

5. Fusion Features
   - Path: visualization/fusion_features/
   - Description: Cross-attention fusion features

6. High-frequency Edges
   - Path: visualization/high_freq_edges/
   - Description: Multiple edge detection results

7. Comparison
   - Path: visualization/comparison/
   - Description: All key results side-by-side
""")


if __name__ == '__main__':
    example_single_visualization()
    example_training_integration()
    explanation_of_outputs()
    
    print("\nExample finished!")
