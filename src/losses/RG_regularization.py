"""
RG Regularization - Renormalization Group (RG) flow based GAN regularization for small dataset training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RGRegularization(nn.Module):
    
    def __init__(self, num_scales=3, coarse_grain_factor=2, lambda_rg=1.0, use_diagonal_fim=True):
        super(RGRegularization, self).__init__()
        self.num_scales = num_scales
        self.coarse_grain_factor = coarse_grain_factor
        self.lambda_rg = lambda_rg
        self.use_diagonal_fim = use_diagonal_fim
        
        self.scale_factors = [coarse_grain_factor ** i for i in range(num_scales)]
        
    def kadanoff_decimation(self, gradient_field, scale_factor):
        if scale_factor == 1:
            return gradient_field
        
        coarse_grained = F.avg_pool2d(
            gradient_field, 
            kernel_size=scale_factor, 
            stride=scale_factor
        )
        
        return coarse_grained
    
    def normalize_gradient_field(self, gradient_field):
        batch_size = gradient_field.shape[0]
        max_vals = gradient_field.view(batch_size, -1).max(dim=1, keepdim=True)[0]
        max_vals = max_vals.view(batch_size, 1, 1, 1)
        
        max_vals = torch.clamp(max_vals, min=1e-8)
        
        normalized = gradient_field / max_vals
        return normalized
    
    def compute_self_dissimilarity(self, gradient_field_fine, gradient_field_coarse):
        gradient_field_coarse_upsampled = F.interpolate(
            gradient_field_coarse,
            size=gradient_field_fine.shape[2:],
            mode='nearest'
        )
        
        psi_fine = self.normalize_gradient_field(gradient_field_fine)
        psi_coarse = self.normalize_gradient_field(gradient_field_coarse_upsampled)
        
        overlap = (psi_fine * psi_coarse).mean(dim=[1, 2, 3])
        
        sd = 1.0 - overlap
        
        return sd.mean()
    
    def compute_fisher_information(self, discriminator, images, condition_images=None, create_graph=True):
        images.requires_grad_(True)
        
        if condition_images is not None:
            logits = discriminator(condition_images, images)
        else:
            logits = discriminator(images)
        
        log_prob_grad = torch.autograd.grad(
            outputs=logits.sum(),
            inputs=images,
            create_graph=create_graph,
            retain_graph=True
        )[0]
        
        fisher_info = (log_prob_grad ** 2).mean()
        
        return fisher_info
    
    def forward(self, discriminator, real_images, fake_images, condition_images=None, return_details=False):
        images = torch.cat([real_images, fake_images], dim=0)
        images.requires_grad_(True)
        
        if condition_images is not None:
            cond = torch.cat([condition_images, condition_images], dim=0)
            discriminator_output = discriminator(cond, images)
        else:
            discriminator_output = discriminator(images)
        
        gradient_field = torch.autograd.grad(
            outputs=discriminator_output.sum(),
            inputs=images,
            create_graph=True,
            retain_graph=True
        )[0]
        
        gradient_field = torch.abs(gradient_field)
        
        total_sd = 0.0
        sd_per_scale = []
        
        for i in range(self.num_scales - 1):
            scale_s = self.scale_factors[i]
            scale_s_plus_1 = self.scale_factors[i + 1]
            
            gradient_field_s = self.kadanoff_decimation(gradient_field, scale_s)
            gradient_field_s_plus_1 = self.kadanoff_decimation(gradient_field, scale_s_plus_1)
            
            sd = self.compute_self_dissimilarity(gradient_field_s, gradient_field_s_plus_1)
            total_sd += sd
            sd_per_scale.append(sd.item())
        
        rg_regularization = total_sd
        
        rg_loss = self.lambda_rg * rg_regularization
        
        if return_details:
            if condition_images is not None:
                cond_for_fisher = torch.cat([condition_images, condition_images], dim=0)
            else:
                cond_for_fisher = None
            fisher_info = self.compute_fisher_information(discriminator, images, cond_for_fisher, create_graph=False)
            
            details = {
                'rg_loss': rg_loss.item(),
                'total_sd': total_sd.item(),
                'sd_per_scale': sd_per_scale,
                'fisher_info': fisher_info.item(),
                'gradient_field_mean': gradient_field.mean().item(),
                'gradient_field_std': gradient_field.std().item()
            }
            return rg_loss, details
        
        return rg_loss


class RGLoss(nn.Module):
    
    def __init__(self, use_lsgan=True, lambda_rg=1.0, num_scales=3,
                 apply_to_discriminator=True, apply_to_generator=False):
        super(RGLoss, self).__init__()
        self.use_lsgan = use_lsgan
        self.apply_to_discriminator = apply_to_discriminator
        self.apply_to_generator = apply_to_generator
        
        if use_lsgan:
            self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.BCEWithLogitsLoss()
        
        self.rg_regularization = RGRegularization(
            num_scales=num_scales,
            lambda_rg=lambda_rg
        )
    
    def discriminator_loss(self, discriminator, real_images, fake_images, return_details=False):
        pred_real = discriminator(real_images)
        pred_fake = discriminator(fake_images.detach())
        
        if self.use_lsgan:
            loss_d_real = self.criterion(pred_real, torch.ones_like(pred_real))
            loss_d_fake = self.criterion(pred_fake, torch.zeros_like(pred_fake))
        else:
            loss_d_real = self.criterion(pred_real, torch.ones_like(pred_real))
            loss_d_fake = self.criterion(pred_fake, torch.zeros_like(pred_fake))
        
        loss_d_gan = (loss_d_real + loss_d_fake) * 0.5
        
        if self.apply_to_discriminator:
            rg_loss, rg_details = self.rg_regularization(
                discriminator, real_images, fake_images, return_details=True
            )
            loss_d = loss_d_gan + rg_loss
        else:
            loss_d = loss_d_gan
            rg_details = {}
        
        if return_details:
            details = {
                'loss_d_gan': loss_d_gan.item(),
                'loss_d_real': loss_d_real.item(),
                'loss_d_fake': loss_d_fake.item(),
                **rg_details
            }
            return loss_d, details
        
        return loss_d
    
    def generator_loss(self, discriminator, fake_images, return_details=False):
        pred_fake = discriminator(fake_images)
        
        if self.use_lsgan:
            loss_g_gan = self.criterion(pred_fake, torch.ones_like(pred_fake))
        else:
            loss_g_gan = self.criterion(pred_fake, torch.ones_like(pred_fake))
        
        if self.apply_to_generator:
            loss_g = loss_g_gan
        else:
            loss_g = loss_g_gan
        
        if return_details:
            details = {
                'loss_g_gan': loss_g_gan.item()
            }
            return loss_g, details
        
        return loss_g


def test_rg():
    
    class SimpleDiscriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 64, 4, 2, 1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(64, 128, 4, 2, 1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(128, 1, 4, 1, 0)
            )
        
        def forward(self, x):
            return self.conv(x)
    
    batch_size = 4
    real_images = torch.randn(batch_size, 1, 256, 256)
    fake_images = torch.randn(batch_size, 1, 256, 256)
    
    discriminator = SimpleDiscriminator()
    
    rg_reg = RGRegularization(num_scales=3, lambda_rg=1.0)
    
    rg_loss, details = rg_reg(discriminator, real_images, fake_images, return_details=True)
    
    print(f"RG Loss: {rg_loss.item():.6f}")
    print(f"Total SD: {details['total_sd']:.6f}")
    print(f"SD per scale: {details['sd_per_scale']}")
    print(f"Fisher Info: {details['fisher_info']:.6f}")
    print(f"Gradient field mean: {details['gradient_field_mean']:.6f}")
    print(f"Gradient field std: {details['gradient_field_std']:.6f}")
    
    print("\nTesting full RG loss...")
    rg_loss_fn = RGLoss(lambda_rg=1.0)
    
    loss_d, d_details = rg_loss_fn.discriminator_loss(
        discriminator, real_images, fake_images, return_details=True
    )
    
    print(f"Discriminator Loss: {loss_d.item():.6f}")
    print(f"  - GAN Loss: {d_details['loss_d_gan']:.6f}")
    print(f"  - RG Loss: {d_details.get('rg_loss', 0):.6f}")
    
    print("\nRG regularization test passed!")


if __name__ == '__main__':
    test_rg()
