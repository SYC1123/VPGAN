# Improved training script - Pure CT-to-PET conversion

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from tqdm import tqdm
import argparse
import json

from src.models.advanced_models import (
    ImprovedUNetGenerator,
    ImprovedPatchGANDiscriminator,
    MultiScaleDiscriminator,
    ImprovedCombinedLoss,
    initialize_weights,
    DecoupledGenerator,
    DecoupledLoss
)
from src.data.dataset_improved import create_improved_data_loaders

try:
    from src.data.dataset_precomputed import create_precomputed_data_loaders
    PRECOMPUTED_AVAILABLE = True
except ImportError:
    PRECOMPUTED_AVAILABLE = False

try:
    from src.losses.RG_regularization import RGRegularization
    RG_AVAILABLE = True
except ImportError:
    RG_AVAILABLE = False
    print("Warning: RG_regularization.py not found, RG regularization will not be used")


def calculate_psnr(generated, target):
    mse = torch.mean((generated - target) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(2.0 / torch.sqrt(mse))
    return psnr.item()


class ImprovedTrainer:
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")
        
        self.output_dir = Path(config['output_dir'])
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.log_dir = self.output_dir / 'logs'
        self.sample_dir = self.output_dir / 'samples'
        
        for dir_path in [self.checkpoint_dir, self.log_dir, self.sample_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(str(self.log_dir))
        
        with open(self.output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        self.use_decoupled = config.get('use_decoupled_generator', False)
        
        if self.use_decoupled:
            use_mask = config.get('use_mask', True)
            self.generator = DecoupledGenerator(
                in_channels=1,
                out_channels=1,
                features=config['features'],
                use_attention=config.get('use_attention', True),
                fusion_resolution=config.get('fusion_resolution', 64),
                dilation_rates=config.get('dilation_rates', [2, 4, 8]),
                blur_sigma=config.get('blur_sigma', 5.0),
                high_suv_threshold=config.get('high_suv_threshold', 0.3),
                use_deep_supervision=config.get('use_deep_supervision', True),
                use_mask=use_mask
            ).to(self.device)
            print(f"[Decoupled Generator] use_mask={use_mask} (Target_B = diff * mask if True, else Target_B = diff)")
            
            self.decoupled_loss = DecoupledLoss(
                lambda_anatomy=config.get('lambda_anatomy', 10.0),
                lambda_lesion=config.get('lambda_lesion', 20.0),
                lambda_l1=config['lambda_l1'],
                lambda_ffl=config.get('lambda_ffl', 1.0),
                lambda_lpips=config.get('lambda_lpips', 10.0),
                use_lpips=config.get('use_lpips', True),
                lesion_weight_factor=config.get('lesion_weight_factor', 50.0),
                device=self.device
            )
        else:
            self.generator = ImprovedUNetGenerator(
                in_channels=1,
                out_channels=1,
                features=config['features'],
                use_attention=config.get('use_attention', True)
            ).to(self.device)
        
        self.use_multiscale_d = config.get('use_multiscale_discriminator', False)
        if self.use_multiscale_d:
            self.discriminator = MultiScaleDiscriminator(
                in_channels=2,
                features=config['features']
            ).to(self.device)
        else:
            self.discriminator = ImprovedPatchGANDiscriminator(
                in_channels=2,
                features=config['features']
            ).to(self.device)
        
        initialize_weights(self.generator)
        initialize_weights(self.discriminator)
        
        print(f"\nModel config:")
        print(f"  Generator: {'DecoupledGenerator' if self.use_decoupled else 'Standard UNet Generator'}")
        print(f"  Features: {config['features']}")
        print(f"  Attention: {config.get('use_attention', True)}")
        if self.use_decoupled:
            print(f"  Fusion resolution: {config.get('fusion_resolution', 64)}")
            print(f"  Dilation rates: {config.get('dilation_rates', [2, 4, 8])}")
            print(f"  Blur sigma: {config.get('blur_sigma', 5.0)}")
            print(f"  High SUV threshold: {config.get('high_suv_threshold', 0.3)}")
            print(f"  Deep supervision: {config.get('use_deep_supervision', True)}")
        print(f"  Multi-scale discriminator: {'enabled' if self.use_multiscale_d else 'disabled'}")
        
        self.optimizer_g = optim.Adam(
            self.generator.parameters(),
            lr=config['lr'],
            betas=(config['beta1'], 0.999)
        )
        
        self.optimizer_d = optim.Adam(
            self.discriminator.parameters(),
            lr=config['lr'],
            betas=(config['beta1'], 0.999)
        )
        
        self.combined_loss = ImprovedCombinedLoss(
            lambda_l1=config['lambda_l1'],
            lambda_perceptual=0.0,
            lambda_ssim=0.0,
            lambda_gradient=0.0,
            lambda_ffl=config.get('lambda_ffl', 1.0),
            lambda_lpips=config.get('lambda_lpips', 10.0),
            use_perceptual=False,
            use_ssim=False,
            use_gradient=False,
            use_ffl=config.get('use_ffl', True),
            use_lpips=config.get('use_lpips', True),
            ffl_alpha=config.get('ffl_alpha', 1.0),
            lesion_weight_factor=config.get('lesion_weight_factor', 50.0),
            device=self.device
        )
        
        scheduler_type = config.get('scheduler', 'cosine')
        
        if scheduler_type == 'cosine':
            self.scheduler_g = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer_g,
                T_max=config['num_epochs'],
                eta_min=config.get('lr_min', 1e-6)
            )
            self.scheduler_d = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer_d,
                T_max=config['num_epochs'],
                eta_min=config.get('lr_min', 1e-6)
            )
            print(f"  LR scheduler: Cosine (min_lr={config.get('lr_min', 1e-6)})")
        else:
            self.scheduler_g = optim.lr_scheduler.StepLR(
                self.optimizer_g,
                step_size=config['lr_decay_epochs'],
                gamma=config['lr_decay_gamma']
            )
            self.scheduler_d = optim.lr_scheduler.StepLR(
                self.optimizer_d,
                step_size=config['lr_decay_epochs'],
                gamma=config['lr_decay_gamma']
            )
            print(f"  LR scheduler: StepLR")
        
        self.use_rg = config.get('use_rg', False)
        if self.use_rg and RG_AVAILABLE:
            self.rg_regularization = RGRegularization(
                num_scales=config.get('rg_scales', 3),
                coarse_grain_factor=config.get('rg_coarse_grain_factor', 2),
                lambda_rg=config.get('lambda_rg', 1.0),
                use_diagonal_fim=True
            )
        elif self.use_rg and not RG_AVAILABLE:
            self.use_rg = False

        
        self.use_amp = config.get('use_amp', False) and torch.cuda.is_available()
        if self.use_amp:
            self.scaler = GradScaler()
            print(f"  AMP training: enabled")
        
        self.use_precomputed_labels = config.get('use_precomputed_labels', False)
        
        if self.use_precomputed_labels and PRECOMPUTED_AVAILABLE:
            print(f"  Using precomputed pseudo-label data loader")
            self.train_loader, self.val_loader = create_precomputed_data_loaders(
                train_dir=config['train_dir'],
                val_dir=config['val_dir'],
                batch_size=config['batch_size'],
                num_workers=config['num_workers'],
                flip_prob=config.get('flip_prob', 0.5),
                slice_range=config.get('slice_range', None),
                scope_json=config.get('scope_json', None),
                position_tolerance=config.get('position_tolerance', 1.2),
                use_precomputed=True
            )
        else:
            if self.use_precomputed_labels and not PRECOMPUTED_AVAILABLE:
                print(f"  Warning: precomputed pseudo-label module not available, falling back to dynamic computation")
            self.train_loader, self.val_loader = create_improved_data_loaders(
                train_dir=config['train_dir'],
                val_dir=config['val_dir'],
                batch_size=config['batch_size'],
                num_workers=config['num_workers'],
                flip_prob=config.get('flip_prob', 0.5),
                slice_range=config.get('slice_range', None),
                scope_json=config.get('scope_json', None),
                position_tolerance=config.get('position_tolerance', 1.2)
            )
        
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_val_psnr = 0.0
        self.patience_counter = 0
        
        print(f"\nTraining config:")
        print(f"  Batch size: {config['batch_size']}")
        print(f"  Epochs: {config['num_epochs']}")
        print(f"  Initial LR: {config['lr']}")
        print(f"  Early stop patience: {config.get('patience', 20)}")
        
        print(f"\nLoss config:")
        print(f"  lambda_L1: {config['lambda_l1']}")
        print(f"  Lesion weight factor: {config.get('lesion_weight_factor', 50.0)}")
        if self.use_decoupled:
            print(f"  lambda_Anatomy: {config.get('lambda_anatomy', 10.0)}")
            print(f"  lambda_Lesion: {config.get('lambda_lesion', 20.0)}")
        if config.get('use_ffl', True):
            print(f"  Focal Frequency Loss (FFL): enabled")
            print(f"    lambda_FFL: {config.get('lambda_ffl', 1.0)}")
            print(f"    FFL_alpha: {config.get('ffl_alpha', 1.0)}")
        else:
            print(f"  Focal Frequency Loss (FFL): disabled")
        if config.get('use_lpips', True):
            print(f"  LPIPS perceptual loss: enabled")
            print(f"    lambda_LPIPS: {config.get('lambda_lpips', 10.0)}")
        else:
            print(f"  LPIPS perceptual loss: disabled")
        print(f"{'='*70}\n")

    def train_epoch(self):
        self.generator.train()
        self.discriminator.train()
        
        epoch_g_loss = 0
        epoch_d_loss = 0
        epoch_psnr = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        
        for batch_idx, batch in enumerate(pbar):
            ct = batch['ct'].to(self.device)
            pet_real = batch['pet'].to(self.device)
            
            self.optimizer_d.zero_grad()
            
            if self.use_amp:
                with autocast():
                    if self.use_decoupled:
                        final_pet, pred_A, pred_B = self.generator(ct, pet_real)
                        pet_fake = final_pet
                    else:
                        pet_fake = self.generator(ct)
                    
                    real_pred = self.discriminator(ct, pet_real)
                    fake_pred = self.discriminator(ct, pet_fake.detach())
                    loss_d, _ = self.combined_loss.compute_discriminator_loss(real_pred, fake_pred)
                    
                    if self.use_rg:
                        rg_disc = self.discriminator.get_global_discriminator() if self.use_multiscale_d else self.discriminator
                        rg_loss = self.rg_regularization(
                            rg_disc, pet_real, pet_fake.detach(), condition_images=ct
                        )
                        loss_d = loss_d + rg_loss
                
                self.scaler.scale(loss_d).backward()
                self.scaler.step(self.optimizer_d)
            else:
                if self.use_decoupled:
                    final_pet, pred_A, pred_B = self.generator(ct, pet_real)
                    pet_fake = final_pet
                else:
                    pet_fake = self.generator(ct)
                
                real_pred = self.discriminator(ct, pet_real)
                fake_pred = self.discriminator(ct, pet_fake.detach())
                loss_d, _ = self.combined_loss.compute_discriminator_loss(real_pred, fake_pred)
                
                rg_loss_value = 0
                if self.use_rg:
                    rg_disc = self.discriminator.get_global_discriminator() if self.use_multiscale_d else self.discriminator
                    rg_loss = self.rg_regularization(
                        rg_disc, pet_real, pet_fake.detach(), condition_images=ct
                    )
                    loss_d = loss_d + rg_loss
                    rg_loss_value = rg_loss.item()
                
                loss_d.backward()
                self.optimizer_d.step()
            
            self.optimizer_g.zero_grad()
            
            if self.use_decoupled:
                if 'target_A' in batch and 'target_B' in batch:
                    target_A = batch['target_A'].to(self.device)
                    target_B = batch['target_B'].to(self.device)
                else:
                    target_A, target_B, _ = self.generator.generate_pseudo_labels(pet_real)
            
            if self.use_amp:
                with autocast():
                    if self.use_decoupled:
                        final_pet, pred_A, pred_B = self.generator(ct, pet_real)
                        
                        fake_pred = self.discriminator(ct, final_pet)
                        loss_g, losses_dict = self.decoupled_loss.compute_generator_loss(
                            fake_pred,
                            final_pet, pred_A, pred_B,
                            pet_real, target_A, target_B
                        )
                        pet_fake = final_pet
                    else:
                        pet_fake = self.generator(ct)
                        fake_pred = self.discriminator(ct, pet_fake)
                        loss_g, losses_dict = self.combined_loss.compute_generator_loss(
                            fake_pred, pet_fake, pet_real
                        )
                
                self.scaler.scale(loss_g).backward()
                self.scaler.step(self.optimizer_g)
                self.scaler.update()
            else:
                if self.use_decoupled:
                    final_pet, pred_A, pred_B = self.generator(ct, pet_real)
                    
                    fake_pred = self.discriminator(ct, final_pet)
                    loss_g, losses_dict = self.decoupled_loss.compute_generator_loss(
                        fake_pred,
                        final_pet, pred_A, pred_B,
                        pet_real, target_A, target_B
                    )
                    pet_fake = final_pet
                else:
                    pet_fake = self.generator(ct)
                    fake_pred = self.discriminator(ct, pet_fake)
                    loss_g, losses_dict = self.combined_loss.compute_generator_loss(
                        fake_pred, pet_fake, pet_real
                    )
                
                loss_g.backward()
                self.optimizer_g.step()
            
            psnr = calculate_psnr(pet_fake.detach(), pet_real)
            
            epoch_g_loss += loss_g.item()
            epoch_d_loss += loss_d.item()
            epoch_psnr += psnr
            
            pbar.set_postfix({
                'G_loss': f'{loss_g.item():.4f}',
                'D_loss': f'{loss_d.item():.4f}',
                'PSNR': f'{psnr:.2f}'
            })
            
            if self.global_step % 10 == 0:
                self.writer.add_scalar('Train/G_loss', loss_g.item(), self.global_step)
                self.writer.add_scalar('Train/D_loss', loss_d.item(), self.global_step)
                self.writer.add_scalar('Train/PSNR', psnr, self.global_step)
                
                if self.use_rg and 'rg_loss_value' in locals() and rg_loss_value > 0:
                    self.writer.add_scalar('Train/RG_loss', rg_loss_value, self.global_step)
                
                for key, value in losses_dict.items():
                    if key != 'total':
                        self.writer.add_scalar(f'Train/{key}_loss', value.item(), self.global_step)
            
            self.global_step += 1
        
        num_batches = len(self.train_loader)
        return {
            'g_loss': epoch_g_loss / num_batches,
            'd_loss': epoch_d_loss / num_batches,
            'psnr': epoch_psnr / num_batches
        }
    
    @torch.no_grad()
    def validate(self):
        self.generator.eval()
        self.discriminator.eval()
        
        val_g_loss = 0
        val_psnr = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            ct = batch['ct'].to(self.device)
            pet_real = batch['pet'].to(self.device)
            
            pet_fake = self.generator(ct)
            fake_pred = self.discriminator(ct, pet_fake)
            
            loss_g, _ = self.combined_loss.compute_generator_loss(
                fake_pred, pet_fake, pet_real
            )
            
            psnr = calculate_psnr(pet_fake, pet_real)
            
            val_g_loss += loss_g.item()
            val_psnr += psnr
        
        num_batches = len(self.val_loader)
        return {
            'g_loss': val_g_loss / num_batches,
            'psnr': val_psnr / num_batches
        }
    
    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'scheduler_g_state_dict': self.scheduler_g.state_dict(),
            'scheduler_d_state_dict': self.scheduler_d.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_psnr': self.best_val_psnr,
            'config': self.config
        }
        
        latest_path = self.checkpoint_dir / 'latest.pth'
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = self.checkpoint_dir / 'best.pth'
            torch.save(checkpoint, best_path)
            print(f"Best model saved: PSNR={self.best_val_psnr:.2f}dB")
        
        if (epoch + 1) % 10 == 0:
            epoch_path = self.checkpoint_dir / f'epoch_{epoch+1}.pth'
            torch.save(checkpoint, epoch_path)
    
    def train(self):
        print(f"\n{'='*70}")
        print("Training started")
        print(f"{'='*70}\n")
        
        patience = self.config.get('patience', 20)
        
        for epoch in range(self.config['num_epochs']):
            self.current_epoch = epoch
            
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
            
            self.scheduler_g.step()
            self.scheduler_d.step()
            
            print(f"\nEpoch {epoch+1}/{self.config['num_epochs']}:")
            print(f"  Train - G_loss: {train_metrics['g_loss']:.4f}, D_loss: {train_metrics['d_loss']:.4f}, PSNR: {train_metrics['psnr']:.2f}dB")
            print(f"  Val   - G_loss: {val_metrics['g_loss']:.4f}, PSNR: {val_metrics['psnr']:.2f}dB")
            print(f"  LR: {self.optimizer_g.param_groups[0]['lr']:.6f}")
            
            self.writer.add_scalar('Val/G_loss', val_metrics['g_loss'], epoch)
            self.writer.add_scalar('Val/PSNR', val_metrics['psnr'], epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer_g.param_groups[0]['lr'], epoch)
            
            is_best = val_metrics['psnr'] > self.best_val_psnr
            if is_best:
                self.best_val_psnr = val_metrics['psnr']
                self.best_val_loss = val_metrics['g_loss']
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            self.save_checkpoint(epoch, is_best)
            
            if self.patience_counter >= patience:
                print(f"\nEarly stopping triggered! {patience} epochs without improvement")
                break
        
        print(f"\n{'='*70}")
        print("Training complete!")
        print(f"Best val PSNR: {self.best_val_psnr:.2f}dB")
        print(f"{'='*70}\n")
        
        self.writer.close()



def main():
    parser = argparse.ArgumentParser(description='CT to PET training')
    
    parser.add_argument('--config', type=str, default=None, help='Path to JSON config file')
    
    parser.add_argument('--train_dir', type=str, default='./data_process/processed_data/train')
    parser.add_argument('--val_dir', type=str, default='./data_process/processed_data/validate')
    parser.add_argument('--output_dir', type=str, default='./output_improved')
    parser.add_argument('--scope_json', type=str, default=None)
    parser.add_argument('--position_tolerance', type=float, default=1.2)
    parser.add_argument('--slice_range', type=int, nargs=2, default=None)
    
    parser.add_argument('--features', type=int, default=64)
    
    parser.add_argument('--use_decoupled_generator', action='store_true', default=False)
    parser.add_argument('--fusion_resolution', type=int, default=64, choices=[32, 64])
    parser.add_argument('--dilation_rates', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--blur_sigma', type=float, default=5.0)
    parser.add_argument('--high_suv_threshold', type=float, default=0.3)
    parser.add_argument('--no_mask', action='store_true', default=False)
    parser.add_argument('--lambda_anatomy', type=float, default=10.0)
    parser.add_argument('--lambda_lesion', type=float, default=20.0)
    parser.add_argument('--use_deep_supervision', action='store_true', default=True)
    parser.add_argument('--no_deep_supervision', dest='use_deep_supervision', action='store_false')
    
    att_group = parser.add_mutually_exclusive_group()
    att_group.add_argument('--use_attention', dest='use_attention', action='store_true')
    att_group.add_argument('--no_attention', dest='use_attention', action='store_false', default=False)
    
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--beta1', type=float, default=0.5)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--flip_prob', type=float, default=0.5)
    
    parser.add_argument('--lambda_l1', type=float, default=100.0)
    parser.add_argument('--lambda_perceptual', type=float, default=15.0)
    parser.add_argument('--lambda_ssim', type=float, default=8.0)
    parser.add_argument('--lambda_gradient', type=float, default=10.0)
    parser.add_argument('--lesion_weight_factor', type=float, default=50.0)
    
    parser.add_argument('--use_ffl', action='store_true', default=False)
    parser.add_argument('--no_ffl', dest='use_ffl', action='store_false')
    parser.add_argument('--lambda_ffl', type=float, default=1.0)
    parser.add_argument('--ffl_alpha', type=float, default=1.0)
    
    parser.add_argument('--use_lpips', action='store_true', default=True)
    parser.add_argument('--no_lpips', dest='use_lpips', action='store_false')
    parser.add_argument('--lambda_lpips', type=float, default=10.0)
    
    parser.add_argument('--scheduler', type=str, default='cosine', choices=['cosine', 'step'])
    parser.add_argument('--lr_min', type=float, default=1e-6)
    parser.add_argument('--lr_decay_epochs', type=int, default=50)
    parser.add_argument('--lr_decay_gamma', type=float, default=0.5)
    
    parser.add_argument('--use_rg', action='store_true', default=True)
    parser.add_argument('--no_rg', dest='use_rg', action='store_false')
    parser.add_argument('--lambda_rg', type=float, default=1.0)
    parser.add_argument('--rg_scales', type=int, default=3)
    parser.add_argument('--rg_coarse_grain_factor', type=int, default=2)
    
    parser.add_argument('--use_multiscale_discriminator', action='store_true', default=False)
    
    parser.add_argument('--use_precomputed_labels', action='store_true', default=False)
    
    parser.add_argument('--patience', type=int, default=20)
    
    args = parser.parse_args()
    config = vars(args)
    
    if args.config is not None:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config_from_file = json.load(f)
            for key, value in config_from_file.items():
                config[key] = value
            print(f"Loaded config from: {args.config}")
        else:
            print(f"Warning: Config file not found: {args.config}")
    
    if 'no_mask' in config:
        config['use_mask'] = not config['no_mask']
    elif 'use_mask' in config:
        config['no_mask'] = not config['use_mask']
    else:
        config['use_mask'] = True
        config['no_mask'] = False
    
    trainer = ImprovedTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
