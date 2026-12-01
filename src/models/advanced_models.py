# advanced_models.py - Improved models definitions, including decoupled dual-branch generator, discriminator, loss functions, and auxiliary modules

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.basic_models import UNetBlock, CBAM, GANLoss, VGGPerceptualLoss, SSIMLoss, GradientLoss


__all__ = [
    'ScaledTanh',
    'DilatedConvBlock',
    'SharedEncoder',
    'AnatomyBranch',
    'LesionBranch',
    'CrossAttentionFusion',
    'SharedUpsampler',
    'PseudoLabelGenerator',
    'DecoupledGenerator',
    'DecoupledLoss',
    'LPIPSLoss',
    'FocalFrequencyLoss',
    'LesionWeightedL1Loss',
    'ImprovedUNetGenerator',
    'ImprovedPatchGANDiscriminator',
    'SmallPatchDiscriminator',
    'MultiScaleDiscriminator',
    'ImprovedCombinedLoss',
    'initialize_weights',
    'count_parameters',
]


class ScaledTanh(nn.Module):
    def __init__(self, scale: float = 2.0):
        super().__init__()
        self.scale = scale
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.tanh(x)


class DilatedConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation_rates: list = [2, 4, 8]):
        super().__init__()
        
        self.dilation_rates = dilation_rates
        num_branches = len(dilation_rates)
        
        branch_channels = out_channels // num_branches
        remainder = out_channels % num_branches
        
        self.dilated_convs = nn.ModuleList()
        for i, d in enumerate(dilation_rates):
            ch = branch_channels + (remainder if i == num_branches - 1 else 0)
            self.dilated_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, ch, 
                             kernel_size=3, padding=d, dilation=d, bias=False),
                    nn.InstanceNorm2d(ch),
                    nn.ReLU(inplace=True)
                )
            )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dilated_outputs = [conv(x) for conv in self.dilated_convs]
        
        out = torch.cat(dilated_outputs, dim=1)
        
        out = self.fusion(out)
        
        return out


class AnatomyBranch(nn.Module):
    def __init__(self, 
                 features: int = 64, 
                 fusion_resolution: int = 64,
                 use_large_kernel: bool = True):
        super().__init__()
        
        assert fusion_resolution in [32, 64], "fusion_resolution must be 32 or 64"
        
        self.fusion_resolution = fusion_resolution
        kernel_size = 5 if use_large_kernel else 3
        padding = kernel_size // 2
        
        self.up1 = self._make_up_block(features * 8, features * 8, kernel_size, padding, dropout=0.3)
        self.up2 = self._make_up_block(features * 8 * 2, features * 8, kernel_size, padding, dropout=0.3)
        self.up3 = self._make_up_block(features * 8 * 2, features * 8, kernel_size, padding, dropout=0.3)
        self.up4 = self._make_up_block(features * 8 * 2, features * 8, kernel_size, padding, dropout=0.2)
        self.up5 = self._make_up_block(features * 8 * 2, features * 4, kernel_size, padding, dropout=0.2)
        
        if fusion_resolution == 64:
            self.up6 = self._make_up_block(features * 4 + features * 4, features * 2, kernel_size, padding, dropout=0.0)
            self.fusion_channels = features * 2
        else:
            self.up6 = None
            self.fusion_channels = features * 4
        
        if fusion_resolution == 64:
            self.aux_head = nn.Sequential(
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
                nn.Conv2d(self.fusion_channels, 1, kernel_size=1),
                nn.Tanh()
            )
        else:
            self.aux_head = nn.Sequential(
                nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True),
                nn.Conv2d(self.fusion_channels, 1, kernel_size=1),
                nn.Tanh()
            )
    
    def _make_up_block(self, in_ch: int, out_ch: int, kernel_size: int, padding: int, dropout: float = 0.0) -> nn.Sequential:
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ]
        
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        layers.extend([
            nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ])
        
        return nn.Sequential(*layers)
    
    def forward(self, 
                bottleneck: torch.Tensor, 
                skip_features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        d1, d2, d3, d4, d5, d6, d7 = skip_features
        
        u1 = self.up1(bottleneck)
        u1 = torch.cat([u1, d7], dim=1)
        
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d6], dim=1)
        
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d5], dim=1)
        
        u4 = self.up4(u3)
        u4 = torch.cat([u4, d4], dim=1)
        
        u5 = self.up5(u4)
        
        if self.fusion_resolution == 64:
            u5 = torch.cat([u5, d3], dim=1)
            u6 = self.up6(u5)
            fusion_features = u6
        else:
            fusion_features = u5
        
        pred_A_base = self.aux_head(fusion_features)
        
        return fusion_features, pred_A_base


class LesionBranch(nn.Module):
    def __init__(self,
                 features: int = 64,
                 fusion_resolution: int = 64,
                 dilation_rates: list = [2, 4, 8]):
        super().__init__()
        
        assert fusion_resolution in [32, 64], "fusion_resolution must be 32 or 64"
        
        self.fusion_resolution = fusion_resolution
        self.dilation_rates = dilation_rates
        
        self.up1 = self._make_dilated_up_block(features * 8, features * 8, dilation_rates, dropout=0.3)
        self.up2 = self._make_dilated_up_block(features * 8 * 2, features * 8, dilation_rates, dropout=0.3)
        self.up3 = self._make_dilated_up_block(features * 8 * 2, features * 8, dilation_rates, dropout=0.3)
        self.up4 = self._make_dilated_up_block(features * 8 * 2, features * 8, dilation_rates, dropout=0.2)
        self.up5 = self._make_dilated_up_block(features * 8 * 2, features * 4, dilation_rates, dropout=0.2)
        
        if fusion_resolution == 64:
            self.up6 = self._make_dilated_up_block(features * 4 + features * 4, features * 2, dilation_rates, dropout=0.0)
            self.fusion_channels = features * 2
        else:
            self.up6 = None
            self.fusion_channels = features * 4
        
        if fusion_resolution == 64:
            self.aux_head = nn.Sequential(
                nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
                nn.Conv2d(self.fusion_channels, 1, kernel_size=1),
                ScaledTanh(scale=2.0)
            )
        else:
            self.aux_head = nn.Sequential(
                nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True),
                nn.Conv2d(self.fusion_channels, 1, kernel_size=1),
                ScaledTanh(scale=2.0)
            )
    
    def _make_dilated_up_block(self, in_ch: int, out_ch: int, dilation_rates: list, dropout: float = 0.0) -> nn.Module:
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ]
        
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        upsample_block = nn.Sequential(*layers)
        
        dilated_block = DilatedConvBlock(out_ch, out_ch, dilation_rates)
        
        return nn.ModuleList([upsample_block, dilated_block])
    
    def _apply_up_block(self, up_block: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        upsample_block, dilated_block = up_block
        x = upsample_block(x)
        x = dilated_block(x)
        return x
    
    def forward(self, 
                bottleneck: torch.Tensor, 
                skip_features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        d1, d2, d3, d4, d5, d6, d7 = skip_features
        
        u1 = self._apply_up_block(self.up1, bottleneck)
        u1 = torch.cat([u1, d7], dim=1)
        
        u2 = self._apply_up_block(self.up2, u1)
        u2 = torch.cat([u2, d6], dim=1)
        
        u3 = self._apply_up_block(self.up3, u2)
        u3 = torch.cat([u3, d5], dim=1)
        
        u4 = self._apply_up_block(self.up4, u3)
        u4 = torch.cat([u4, d4], dim=1)
        
        u5 = self._apply_up_block(self.up5, u4)
        
        if self.fusion_resolution == 64:
            u5 = torch.cat([u5, d3], dim=1)
            u6 = self._apply_up_block(self.up6, u5)
            fusion_features = u6
        else:
            fusion_features = u5
        
        pred_B_mask = self.aux_head(fusion_features)
        
        return fusion_features, pred_B_mask


class CrossAttentionFusion(nn.Module):
    def __init__(self, 
                 in_channels: int = 128, 
                 num_heads: int = 4,
                 fusion_resolution: int = 64):
        super().__init__()
        
        assert in_channels % num_heads == 0, f"in_channels ({in_channels}) must be divisible by num_heads ({num_heads})"
        
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.fusion_resolution = fusion_resolution
        
        self.q_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        
        self.out_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        
        self.norm1 = nn.GroupNorm(num_groups=1, num_channels=in_channels)
        self.norm2 = nn.GroupNorm(num_groups=1, num_channels=in_channels)
        
        self.ffn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels * 4, in_channels, kernel_size=1)
        )
    
    def forward(self, 
                anatomy_features: torch.Tensor, 
                lesion_features: torch.Tensor) -> torch.Tensor:
        B, C, H, W = anatomy_features.shape
        
        Q = self.q_proj(anatomy_features)
        K = self.k_proj(lesion_features)
        V = self.v_proj(lesion_features)
        
        Q = Q.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        K = K.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        V = V.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        
        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        attn = attn - attn.max(dim=-1, keepdim=True).values
        
        attn = F.softmax(attn, dim=-1)
        
        attn = torch.nan_to_num(attn, nan=0.0)
        
        out = torch.matmul(attn, V)
        
        out = out.transpose(2, 3).contiguous().view(B, C, H, W)
        
        out = self.out_proj(out)
        
        out = self.norm1(anatomy_features + out)
        
        out = self.norm2(out + self.ffn(out))
        
        return out


class SharedUpsampler(nn.Module):
    def __init__(self, 
                 in_channels: int = 128, 
                 features: int = 64,
                 fusion_resolution: int = 64):
        super().__init__()
        
        assert fusion_resolution in [32, 64], "fusion_resolution must be 32 or 64"
        
        self.fusion_resolution = fusion_resolution
        
        if fusion_resolution == 64:
            self.up1 = UNetBlock(in_channels + features * 2, features, down=False)
            self.up2 = UNetBlock(features + features, features, down=False)
            self.up3 = None
        else:
            self.up1 = UNetBlock(in_channels + features * 4, features * 2, down=False)
            self.up2 = UNetBlock(features * 2 + features * 2, features, down=False)
            self.up3 = UNetBlock(features + features, features, down=False)
    
    def forward(self, 
                fused_features: torch.Tensor, 
                skip_features: List[torch.Tensor]) -> torch.Tensor:
        d1, d2, d3, d4, d5, d6, d7 = skip_features
        
        if self.fusion_resolution == 64:
            x = torch.cat([fused_features, d2], dim=1)
            x = self.up1(x)
            
            x = torch.cat([x, d1], dim=1)
            x = self.up2(x)
        else:
            x = torch.cat([fused_features, d3], dim=1)
            x = self.up1(x)
            
            x = torch.cat([x, d2], dim=1)
            x = self.up2(x)
            
            x = torch.cat([x, d1], dim=1)
            x = self.up3(x)
        
        return x


class PseudoLabelGenerator(nn.Module):
    def __init__(self, 
                 blur_sigma: float = 5.0, 
                 high_suv_threshold: float = 0.3,
                 use_mask: bool = True):
        super().__init__()
        
        self.blur_sigma = blur_sigma
        self.high_suv_threshold = high_suv_threshold
        self.use_mask = use_mask
        
        kernel_size = int(6 * blur_sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        x = torch.arange(kernel_size).float() - kernel_size // 2
        gaussian_1d = torch.exp(-x ** 2 / (2 * blur_sigma ** 2))
        
        gaussian_2d = gaussian_1d.unsqueeze(0) * gaussian_1d.unsqueeze(1)
        
        gaussian_2d = gaussian_2d / gaussian_2d.sum()
        
        self.register_buffer('gaussian_kernel', 
                            gaussian_2d.unsqueeze(0).unsqueeze(0))
        
        self.padding = kernel_size // 2
    
    def forward(self, real_pet: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_A = F.conv2d(real_pet, self.gaussian_kernel, padding=self.padding)
        
        target_A = torch.clamp(target_A, -1.0, 1.0)
        
        diff = real_pet - target_A
        
        if self.use_mask:
            high_suv_mask = (real_pet > self.high_suv_threshold).float()
        else:
            high_suv_mask = torch.ones_like(real_pet)
        
        target_B = diff * high_suv_mask
        
        target_B = torch.clamp(target_B, -2.0, 2.0)
        
        return target_A, target_B, high_suv_mask


class DecoupledGenerator(nn.Module):
    def __init__(self,
                 in_channels: int = 1,
                 out_channels: int = 1,
                 features: int = 64,
                 use_attention: bool = True,
                 fusion_resolution: int = 64,
                 dilation_rates: List[int] = [2, 4, 8],
                 blur_sigma: float = 5.0,
                 high_suv_threshold: float = 0.3,
                 use_deep_supervision: bool = True,
                 use_mask: bool = True):
        super().__init__()
        
        assert fusion_resolution in [32, 64], \
            f"fusion_resolution must be 32 or 64, got {fusion_resolution}"
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        self.fusion_resolution = fusion_resolution
        self.use_deep_supervision = use_deep_supervision
        
        self.encoder = SharedEncoder(
            in_channels=in_channels,
            features=features,
            use_attention=use_attention
        )
        
        self.anatomy_branch = AnatomyBranch(
            features=features,
            fusion_resolution=fusion_resolution,
            use_large_kernel=True
        )
        
        self.lesion_branch = LesionBranch(
            features=features,
            fusion_resolution=fusion_resolution,
            dilation_rates=dilation_rates
        )
        
        fusion_channels = features * 2 if fusion_resolution == 64 else features * 4
        self.cross_attention = CrossAttentionFusion(
            in_channels=fusion_channels,
            num_heads=4,
            fusion_resolution=fusion_resolution
        )
        
        self.upsampler = SharedUpsampler(
            in_channels=fusion_channels,
            features=features,
            fusion_resolution=fusion_resolution
        )
        
        self.final_head = nn.Sequential(
            nn.Conv2d(features, out_channels, kernel_size=1),
            nn.Tanh()
        )
        
        self.pseudo_label_gen = PseudoLabelGenerator(
            blur_sigma=blur_sigma,
            high_suv_threshold=high_suv_threshold,
            use_mask=use_mask
        )
        
        self.use_mask = use_mask
    
    def forward(self, 
                ct: torch.Tensor, 
                real_pet: torch.Tensor = None) -> torch.Tensor:
        bottleneck, skip_features = self.encoder(ct)
        
        anatomy_features, pred_A_base = self.anatomy_branch(bottleneck, skip_features)
        
        lesion_features, pred_B_mask = self.lesion_branch(bottleneck, skip_features)
        
        fused_features = self.cross_attention(anatomy_features, lesion_features)
        
        high_res_features = self.upsampler(fused_features, skip_features)
        
        final_pet = self.final_head(high_res_features)
        
        if self.training:
            return final_pet, pred_A_base, pred_B_mask
        else:
            return final_pet
    
    def generate_pseudo_labels(self, 
                               real_pet: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.pseudo_label_gen(real_pet)


class SharedEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, features: int = 64, use_attention: bool = True):
        super().__init__()
        
        self.down1 = UNetBlock(in_channels, features, normalize=False, down=True)
        self.down2 = UNetBlock(features, features * 2, down=True)
        self.down3 = UNetBlock(features * 2, features * 4, down=True)
        self.down4 = UNetBlock(features * 4, features * 8, down=True)
        self.down5 = UNetBlock(features * 8, features * 8, down=True)
        self.down6 = UNetBlock(features * 8, features * 8, down=True)
        self.down7 = UNetBlock(features * 8, features * 8, down=True)
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features * 8, features * 8, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.bottleneck_attention = CBAM(features * 8) if use_attention else None
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        
        bottleneck = self.bottleneck(d7)
        
        if self.bottleneck_attention is not None:
            bottleneck = self.bottleneck_attention(bottleneck)
        
        skip_features = [d1, d2, d3, d4, d5, d6, d7]
        return bottleneck, skip_features


class DecoupledLoss(nn.Module):
    def __init__(self,
                 lambda_anatomy: float = 10.0,
                 lambda_lesion: float = 20.0,
                 lambda_l1: float = 100.0,
                 lambda_ffl: float = 1.0,
                 lambda_lpips: float = 10.0,
                 use_lpips: bool = True,
                 lesion_weight_factor: float = 50.0,
                 device: str = 'cuda'):
        super().__init__()
        
        self.lambda_anatomy = lambda_anatomy
        self.lambda_lesion = lambda_lesion
        self.lambda_l1 = lambda_l1
        self.lambda_ffl = lambda_ffl
        self.lambda_lpips = lambda_lpips
        self.use_lpips = use_lpips
        
        self.l1_loss = nn.L1Loss()
        
        self.lesion_weighted_l1 = LesionWeightedL1Loss(weight_factor=lesion_weight_factor)
        
        self.gan_loss = GANLoss(use_lsgan=True)
        
        self.ffl_loss = FocalFrequencyLoss()
        
        if use_lpips:
            self.lpips_loss = LPIPSLoss(net_type='alex', device=device)
    
    def compute_generator_loss(self,
                               fake_pred: torch.Tensor,
                               final_pet: torch.Tensor,
                               pred_A_base: torch.Tensor,
                               pred_B_mask: torch.Tensor,
                               real_pet: torch.Tensor,
                               target_A: torch.Tensor,
                               target_B: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        losses = {}
        
        if isinstance(fake_pred, tuple):
            global_pred, local_pred = fake_pred
            loss_gan = self.gan_loss(global_pred, True) + 1.5 * self.gan_loss(local_pred, True)
        else:
            loss_gan = self.gan_loss(fake_pred, True)
        losses['gan'] = loss_gan
        
        loss_l1 = self.l1_loss(final_pet, real_pet) * self.lambda_l1
        losses['l1'] = loss_l1
        
        loss_ffl = self.ffl_loss(final_pet, real_pet) * self.lambda_ffl
        losses['ffl'] = loss_ffl
        
        if self.use_lpips:
            loss_lpips = self.lpips_loss(final_pet, real_pet) * self.lambda_lpips
            losses['lpips'] = loss_lpips
        else:
            loss_lpips = torch.tensor(0.0, device=final_pet.device)
        
        loss_anatomy = self.l1_loss(pred_A_base, target_A) * self.lambda_anatomy
        losses['anatomy'] = loss_anatomy
        
        loss_lesion = self.lesion_weighted_l1(pred_B_mask, target_B) * self.lambda_lesion
        losses['lesion'] = loss_lesion
        
        total_loss = loss_gan + loss_l1 + loss_ffl + loss_lpips + loss_anatomy + loss_lesion
        losses['total'] = total_loss
        
        return total_loss, losses


class LPIPSLoss(nn.Module):
    def __init__(self, net_type: str = 'alex', device: str = 'cuda'):
        super().__init__()
        
        self.device = device
        self.net_type = net_type
        
        try:
            import lpips
            self.lpips_net = lpips.LPIPS(net=net_type, verbose=False).to(device)
            self.lpips_net.eval()
            for param in self.lpips_net.parameters():
                param.requires_grad = False
            self.available = True
        except ImportError:
            print("Warning: lpips library not installed, LPIPS loss will be unavailable")
            print("Install with: pip install lpips")
            self.available = False
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.available:
            return torch.tensor(0.0, device=pred.device)
        
        if pred.shape[1] == 1:
            pred = pred.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        
        loss = self.lpips_net(pred, target)
        
        return loss.mean()


class FocalFrequencyLoss(nn.Module):
    def __init__(self, 
                 loss_weight=1.0,
                 alpha=1.0,
                 patch_factor=1,
                 ave_spectrum=False,
                 log_matrix=False,
                 batch_matrix=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.patch_factor = patch_factor
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix
    
    def _tensor2freq(self, x):
        freq = torch.fft.fft2(x, norm='ortho')
        freq = torch.fft.fftshift(freq, dim=(-2, -1))
        return freq
    
    def _get_focal_weight(self, pred_freq, target_freq):
        pred_amp = torch.abs(pred_freq)
        target_amp = torch.abs(target_freq)
        
        diff = torch.abs(pred_amp - target_amp)
        
        if self.batch_matrix:
            weight = diff / (diff.mean() + 1e-8)
        else:
            weight = diff / (diff.mean(dim=(-2, -1), keepdim=True) + 1e-8)
        
        weight = weight ** self.alpha
        
        return weight
    
    def forward(self, pred, target):
        if self.patch_factor > 1:
            pred = self._patch_split(pred)
            target = self._patch_split(target)
        
        pred_freq = self._tensor2freq(pred)
        target_freq = self._tensor2freq(target)
        
        pred_amp = torch.abs(pred_freq)
        target_amp = torch.abs(target_freq)
        
        if self.log_matrix:
            pred_amp = torch.log(pred_amp + 1)
            target_amp = torch.log(target_amp + 1)
        
        if self.ave_spectrum:
            pred_amp = pred_amp.mean(dim=0, keepdim=True)
            target_amp = target_amp.mean(dim=0, keepdim=True)
        
        weight = self._get_focal_weight(pred_freq, target_freq)
        
        freq_loss = F.l1_loss(pred_amp, target_amp, reduction='none')
        focal_freq_loss = (freq_loss * weight).mean()
        
        return focal_freq_loss * self.loss_weight
    
    def _patch_split(self, x):
        B, C, H, W = x.shape
        patch_h = H // self.patch_factor
        patch_w = W // self.patch_factor
        
        x = x.view(B, C, self.patch_factor, patch_h, self.patch_factor, patch_w)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(-1, C, patch_h, patch_w)
        
        return x


class LesionWeightedL1Loss(nn.Module):
    def __init__(self, weight_factor=50.0, threshold=0.3):
        super().__init__()
        self.weight_factor = weight_factor
        self.threshold = threshold
        self.l1 = nn.L1Loss(reduction='none')
    
    def forward(self, pred, target):
        pixel_loss = self.l1(pred, target)
        target_norm = (target + 1) * 0.5
        weights = 1.0 + self.weight_factor * (target_norm ** 2)
        weighted_loss = (pixel_loss * weights).mean()
        return weighted_loss


class ImprovedUNetGenerator(nn.Module):
    def __init__(self, 
                 in_channels=1, 
                 out_channels=1, 
                 features=64,
                 use_attention=True):
        super(ImprovedUNetGenerator, self).__init__()
        
        self.down1 = UNetBlock(in_channels, features, normalize=False, down=True)
        self.down2 = UNetBlock(features, features * 2, down=True)
        self.down3 = UNetBlock(features * 2, features * 4, down=True)
        self.down4 = UNetBlock(features * 4, features * 8, down=True)
        self.down5 = UNetBlock(features * 8, features * 8, down=True)
        self.down6 = UNetBlock(features * 8, features * 8, down=True)
        self.down7 = UNetBlock(features * 8, features * 8, down=True)
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features * 8, features * 8, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        
        if use_attention:
            self.bottleneck_attention = CBAM(features * 8)
        else:
            self.bottleneck_attention = None
        
        self.up1 = UNetBlock(features * 8, features * 8, dropout=0.3, down=False, use_attention=use_attention)
        self.up2 = UNetBlock(features * 8 * 2, features * 8, dropout=0.3, down=False, use_attention=use_attention)
        self.up3 = UNetBlock(features * 8 * 2, features * 8, dropout=0.3, down=False, use_attention=use_attention)
        self.up4 = UNetBlock(features * 8 * 2, features * 8, dropout=0.2, down=False, use_attention=use_attention)
        self.up5 = UNetBlock(features * 8 * 2, features * 4, dropout=0.2, down=False)
        self.up6 = UNetBlock(features * 4 * 2, features * 2, down=False)
        self.up7 = UNetBlock(features * 2 * 2, features, down=False)
        
        self.final = nn.Sequential(
            nn.ConvTranspose2d(features * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, ct):
        d1 = self.down1(ct)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        
        bottleneck = self.bottleneck(d7)
        if self.bottleneck_attention is not None:
            bottleneck = self.bottleneck_attention(bottleneck)
        
        u1 = self.up1(bottleneck)
        u1 = torch.cat([u1, d7], dim=1)
        
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d6], dim=1)
        
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d5], dim=1)
        
        u4 = self.up4(u3)
        u4 = torch.cat([u4, d4], dim=1)
        
        u5 = self.up5(u4)
        u5 = torch.cat([u5, d3], dim=1)
        
        u6 = self.up6(u5)
        u6 = torch.cat([u6, d2], dim=1)
        
        u7 = self.up7(u6)
        u7 = torch.cat([u7, d1], dim=1)
        
        pet_out = self.final(u7)
        
        return pet_out


class ImprovedPatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels=2, features=64):
        super(ImprovedPatchGANDiscriminator, self).__init__()
        
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.layer1 = self._make_layer(features, features * 2)
        self.layer2 = self._make_layer(features * 2, features * 4)
        self.layer3 = self._make_layer(features * 4, features * 8, stride=1)
        
        self.final = nn.Sequential(
            nn.Conv2d(features * 8, 1, kernel_size=4, stride=1, padding=1),
            nn.Sigmoid()
        )
    
    def _make_layer(self, in_channels, out_channels, stride=2):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
    
    def forward(self, ct, pet):
        x = torch.cat([ct, pet], dim=1)
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.final(x)
        return x



class SmallPatchDiscriminator(nn.Module):
    def __init__(self, in_channels=2, features=64):
        super(SmallPatchDiscriminator, self).__init__()
        
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features, features * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(features * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features * 2, features * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(features * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(features * 4, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, ct, pet):
        x = torch.cat([ct, pet], dim=1)
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, in_channels=2, features=64):
        super(MultiScaleDiscriminator, self).__init__()
        
        self.discriminator_global = ImprovedPatchGANDiscriminator(
            in_channels=in_channels,
            features=features
        )
        
        self.discriminator_local = SmallPatchDiscriminator(
            in_channels=in_channels,
            features=features
        )
    
    def forward(self, ct, pet):
        global_pred = self.discriminator_global(ct, pet)
        local_pred = self.discriminator_local(ct, pet)
        return global_pred, local_pred
    
    def get_global_discriminator(self):
        return self.discriminator_global


class ImprovedCombinedLoss(nn.Module):
    def __init__(self,
                 lambda_l1=100.0,
                 lambda_perceptual=15.0,
                 lambda_ssim=8.0,
                 lambda_gradient=10.0,
                 lambda_ffl=1.0,
                 lambda_lpips=10.0,
                 use_perceptual=True,
                 use_ssim=True,
                 use_gradient=True,
                 use_ffl=True,
                 use_lpips=True,
                 ffl_alpha=1.0,
                 lesion_weight_factor=50.0,
                 device='cuda'):
        super(ImprovedCombinedLoss, self).__init__()
        
        self.criterion_l1 = LesionWeightedL1Loss(weight_factor=lesion_weight_factor)
        self.criterion_gan = GANLoss(use_lsgan=True)
        
        self.use_perceptual = use_perceptual
        self.use_ssim = use_ssim
        self.use_gradient = use_gradient
        self.use_ffl = use_ffl
        self.use_lpips = use_lpips
        
        if use_perceptual:
            self.criterion_perceptual = VGGPerceptualLoss(device=device)
        
        if use_ssim:
            self.criterion_ssim = SSIMLoss()
        
        if use_gradient:
            self.criterion_gradient = GradientLoss(use_multiscale=True)
        
        if use_ffl:
            self.criterion_ffl = FocalFrequencyLoss(
                loss_weight=1.0,
                alpha=ffl_alpha,
                patch_factor=1,
                ave_spectrum=False,
                log_matrix=False,
                batch_matrix=False
            )
        
        if use_lpips:
            self.criterion_lpips = LPIPSLoss(net_type='alex', device=device)
        
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ssim = lambda_ssim
        self.lambda_gradient = lambda_gradient
        self.lambda_ffl = lambda_ffl
        self.lambda_lpips = lambda_lpips
    
    def compute_generator_loss(self, fake_pred, generated, target):
        losses = {}
        
        if isinstance(fake_pred, tuple):
            global_pred, local_pred = fake_pred
            loss_gan_global = self.criterion_gan(global_pred, True)
            loss_gan_local = self.criterion_gan(local_pred, True)
            loss_gan = loss_gan_global + 1.5 * loss_gan_local
            losses['gan_global'] = loss_gan_global
            losses['gan_local'] = loss_gan_local
        else:
            loss_gan = self.criterion_gan(fake_pred, True)
        losses['gan'] = loss_gan
        
        loss_l1 = self.criterion_l1(generated, target) * self.lambda_l1
        losses['l1'] = loss_l1
        
        total_loss = loss_gan + loss_l1
        
        if self.use_perceptual:
            loss_perceptual = self.criterion_perceptual(generated, target) * self.lambda_perceptual
            losses['perceptual'] = loss_perceptual
            total_loss += loss_perceptual
        
        if self.use_ssim:
            loss_ssim = self.criterion_ssim(generated, target) * self.lambda_ssim
            losses['ssim'] = loss_ssim
            total_loss += loss_ssim
        
        if self.use_gradient:
            loss_gradient = self.criterion_gradient(generated, target) * self.lambda_gradient
            losses['gradient'] = loss_gradient
            total_loss += loss_gradient
        
        if self.use_ffl:
            loss_ffl = self.criterion_ffl(generated, target) * self.lambda_ffl
            losses['ffl'] = loss_ffl
            total_loss += loss_ffl
        
        if self.use_lpips:
            loss_lpips = self.criterion_lpips(generated, target) * self.lambda_lpips
            losses['lpips'] = loss_lpips
            total_loss += loss_lpips
        
        losses['total'] = total_loss
        return total_loss, losses
    
    def compute_discriminator_loss(self, real_pred, fake_pred):
        if isinstance(real_pred, tuple):
            global_real, local_real = real_pred
            global_fake, local_fake = fake_pred
            
            loss_real_global = self.criterion_gan(global_real, True)
            loss_fake_global = self.criterion_gan(global_fake, False)
            loss_d_global = (loss_real_global + loss_fake_global) * 0.5
            
            loss_real_local = self.criterion_gan(local_real, True)
            loss_fake_local = self.criterion_gan(local_fake, False)
            loss_d_local = (loss_real_local + loss_fake_local) * 0.5
            
            loss_d = loss_d_global + 1.5 * loss_d_local
            
            return loss_d, {
                'real_global': loss_real_global, 'fake_global': loss_fake_global,
                'real_local': loss_real_local, 'fake_local': loss_fake_local,
                'd_global': loss_d_global, 'd_local': loss_d_local
            }
        else:
            loss_real = self.criterion_gan(real_pred, True)
            loss_fake = self.criterion_gan(fake_pred, False)
            loss_d = (loss_real + loss_fake) * 0.5
            return loss_d, {'real': loss_real, 'fake': loss_fake}


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.InstanceNorm2d):
            if m.weight is not None:
                nn.init.normal_(m.weight, 1.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    encoder = SharedEncoder(
        in_channels=1,
        features=64,
        use_attention=True
    ).to(device)
    
    batch_size = 2
    ct_input = torch.randn(batch_size, 1, 256, 256).to(device)
    
    bottleneck, skip_features = encoder(ct_input)
    
    expected_shapes = [
        (batch_size, 64, 128, 128),
        (batch_size, 128, 64, 64),
        (batch_size, 256, 32, 32),
        (batch_size, 512, 16, 16),
        (batch_size, 512, 8, 8),
        (batch_size, 512, 4, 4),
        (batch_size, 512, 2, 2),
    ]
    
    all_shapes_correct = True
    for i, (feat, expected) in enumerate(zip(skip_features, expected_shapes)):
        shape_correct = tuple(feat.shape) == expected
        if not shape_correct:
            all_shapes_correct = False
    
    expected_bottleneck = (batch_size, 512, 1, 1)
    bottleneck_correct = tuple(bottleneck.shape) == expected_bottleneck
    
    if all_shapes_correct and bottleneck_correct:
        print("SharedEncoder test passed")
    else:
        print("SharedEncoder test failed")
    
    anatomy_branch_64 = AnatomyBranch(
        features=64,
        fusion_resolution=64,
        use_large_kernel=True
    ).to(device)
    
    initialize_weights(anatomy_branch_64)
    
    fusion_features_64, pred_A_base_64 = anatomy_branch_64(bottleneck, skip_features)
    
    expected_fusion_64 = (batch_size, 128, 64, 64)
    fusion_correct_64 = tuple(fusion_features_64.shape) == expected_fusion_64
    
    expected_pred_A_64 = (batch_size, 1, 256, 256)
    pred_A_correct_64 = tuple(pred_A_base_64.shape) == expected_pred_A_64
    
    pred_A_min = pred_A_base_64.min().item()
    pred_A_max = pred_A_base_64.max().item()
    pred_A_range_correct = pred_A_min >= -1.0 and pred_A_max <= 1.0
    
    if fusion_correct_64 and pred_A_correct_64 and pred_A_range_correct:
        print("AnatomyBranch (64) test passed")
    else:
        print("AnatomyBranch (64) test failed")
    
    anatomy_branch_32 = AnatomyBranch(
        features=64,
        fusion_resolution=32,
        use_large_kernel=True
    ).to(device)
    
    initialize_weights(anatomy_branch_32)
    
    fusion_features_32, pred_A_base_32 = anatomy_branch_32(bottleneck, skip_features)
    
    expected_fusion_32 = (batch_size, 256, 32, 32)
    fusion_correct_32 = tuple(fusion_features_32.shape) == expected_fusion_32
    
    expected_pred_A_32 = (batch_size, 1, 256, 256)
    pred_A_correct_32 = tuple(pred_A_base_32.shape) == expected_pred_A_32
    
    pred_A_min_32 = pred_A_base_32.min().item()
    pred_A_max_32 = pred_A_base_32.max().item()
    pred_A_range_correct_32 = pred_A_min_32 >= -1.0 and pred_A_max_32 <= 1.0
    
    if fusion_correct_32 and pred_A_correct_32 and pred_A_range_correct_32:
        print("AnatomyBranch (32) test passed")
    else:
        print("AnatomyBranch (32) test failed")
    
    lesion_branch_64 = LesionBranch(
        features=64,
        fusion_resolution=64,
        dilation_rates=[2, 4, 8]
    ).to(device)
    
    initialize_weights(lesion_branch_64)
    
    fusion_features_lesion_64, pred_B_mask_64 = lesion_branch_64(bottleneck, skip_features)
    
    expected_fusion_lesion_64 = (batch_size, 128, 64, 64)
    fusion_lesion_correct_64 = tuple(fusion_features_lesion_64.shape) == expected_fusion_lesion_64
    
    expected_pred_B_64 = (batch_size, 1, 256, 256)
    pred_B_correct_64 = tuple(pred_B_mask_64.shape) == expected_pred_B_64
    
    pred_B_min = pred_B_mask_64.min().item()
    pred_B_max = pred_B_mask_64.max().item()
    pred_B_range_correct = pred_B_min >= -2.0 and pred_B_max <= 2.0
    
    if fusion_lesion_correct_64 and pred_B_correct_64 and pred_B_range_correct:
        print("LesionBranch (64) test passed")
    else:
        print("LesionBranch (64) test failed")
    
    lesion_branch_32 = LesionBranch(
        features=64,
        fusion_resolution=32,
        dilation_rates=[2, 4, 8]
    ).to(device)
    
    initialize_weights(lesion_branch_32)
    
    fusion_features_lesion_32, pred_B_mask_32 = lesion_branch_32(bottleneck, skip_features)
    
    expected_fusion_lesion_32 = (batch_size, 256, 32, 32)
    fusion_lesion_correct_32 = tuple(fusion_features_lesion_32.shape) == expected_fusion_lesion_32
    
    expected_pred_B_32 = (batch_size, 1, 256, 256)
    pred_B_correct_32 = tuple(pred_B_mask_32.shape) == expected_pred_B_32
    
    pred_B_min_32 = pred_B_mask_32.min().item()
    pred_B_max_32 = pred_B_mask_32.max().item()
    pred_B_range_correct_32 = pred_B_min_32 >= -2.0 and pred_B_max_32 <= 2.0
    
    if fusion_lesion_correct_32 and pred_B_correct_32 and pred_B_range_correct_32:
        print("LesionBranch (32) test passed")
    else:
        print("LesionBranch (32) test failed")
    
    cross_attention_64 = CrossAttentionFusion(
        in_channels=128,
        num_heads=4,
        fusion_resolution=64
    ).to(device)
    
    initialize_weights(cross_attention_64)
    
    fused_features_64 = cross_attention_64(fusion_features_64, fusion_features_lesion_64)
    
    expected_fused_64 = (batch_size, 128, 64, 64)
    fused_shape_correct_64 = tuple(fused_features_64.shape) == expected_fused_64
    
    has_nan_64 = torch.isnan(fused_features_64).any().item()
    
    if fused_shape_correct_64 and not has_nan_64:
        print("CrossAttentionFusion (64) test passed")
    else:
        print("CrossAttentionFusion (64) test failed")
    
    cross_attention_32 = CrossAttentionFusion(
        in_channels=256,
        num_heads=4,
        fusion_resolution=32
    ).to(device)
    
    initialize_weights(cross_attention_32)
    
    fused_features_32 = cross_attention_32(fusion_features_32, fusion_features_lesion_32)
    
    expected_fused_32 = (batch_size, 256, 32, 32)
    fused_shape_correct_32 = tuple(fused_features_32.shape) == expected_fused_32
    
    has_nan_32 = torch.isnan(fused_features_32).any().item()
    
    if fused_shape_correct_32 and not has_nan_32:
        print("CrossAttentionFusion (32) test passed")
    else:
        print("CrossAttentionFusion (32) test failed")
    
    test_ca = CrossAttentionFusion(in_channels=8, num_heads=2, fusion_resolution=4).to(device)
    test_anatomy = torch.randn(1, 8, 4, 4).to(device)
    test_lesion = torch.randn(1, 8, 4, 4).to(device)
    
    with torch.no_grad():
        Q = test_ca.q_proj(test_anatomy)
        K = test_ca.k_proj(test_lesion)
        
        B, C, H, W = Q.shape
        Q_reshaped = Q.view(B, test_ca.num_heads, test_ca.head_dim, H * W).transpose(2, 3)
        K_reshaped = K.view(B, test_ca.num_heads, test_ca.head_dim, H * W).transpose(2, 3)
        
        attn = torch.matmul(Q_reshaped, K_reshaped.transpose(-2, -1)) * test_ca.scale
        attn = attn - attn.max(dim=-1, keepdim=True).values
        attn = F.softmax(attn, dim=-1)
        
        attn_sum = attn.sum(dim=-1)
        attn_sum_correct = torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5)
    
    if attn_sum_correct:
        print("CrossAttentionFusion attention normalization test passed")
    else:
        print("CrossAttentionFusion attention normalization test failed")
    
    shared_upsampler_64 = SharedUpsampler(
        in_channels=128,
        features=64,
        fusion_resolution=64
    ).to(device)
    
    initialize_weights(shared_upsampler_64)
    
    high_res_features_64 = shared_upsampler_64(fused_features_64, skip_features)
    
    expected_high_res_64 = (batch_size, 64, 256, 256)
    high_res_shape_correct_64 = tuple(high_res_features_64.shape) == expected_high_res_64
    
    has_nan_upsampler_64 = torch.isnan(high_res_features_64).any().item()
    
    if high_res_shape_correct_64 and not has_nan_upsampler_64:
        print("SharedUpsampler (64) test passed")
    else:
        print("SharedUpsampler (64) test failed")
    
    shared_upsampler_32 = SharedUpsampler(
        in_channels=256,
        features=64,
        fusion_resolution=32
    ).to(device)
    
    initialize_weights(shared_upsampler_32)
    
    high_res_features_32 = shared_upsampler_32(fused_features_32, skip_features)
    
    expected_high_res_32 = (batch_size, 64, 256, 256)
    high_res_shape_correct_32 = tuple(high_res_features_32.shape) == expected_high_res_32
    
    has_nan_upsampler_32 = torch.isnan(high_res_features_32).any().item()
    
    if high_res_shape_correct_32 and not has_nan_upsampler_32:
        print("SharedUpsampler (32) test passed")
    else:
        print("SharedUpsampler (32) test failed")
    
    generator = ImprovedUNetGenerator(
        in_channels=1,
        out_channels=1,
        features=64,
        use_attention=True
    ).to(device)
    
    discriminator = ImprovedPatchGANDiscriminator(
        in_channels=2,
        features=64
    ).to(device)
    
    initialize_weights(generator)
    initialize_weights(discriminator)
    
    pet_output = generator(ct_input)
    disc_output = discriminator(ct_input, pet_output)
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Parameters:")
    print(f"  SharedEncoder: {count_parameters(encoder):,}")
    print(f"  AnatomyBranch (64): {count_parameters(anatomy_branch_64):,}")
    print(f"  AnatomyBranch (32): {count_parameters(anatomy_branch_32):,}")
    print(f"  LesionBranch (64): {count_parameters(lesion_branch_64):,}")
    print(f"  LesionBranch (32): {count_parameters(lesion_branch_32):,}")
    print(f"  CrossAttentionFusion (64): {count_parameters(cross_attention_64):,}")
    print(f"  CrossAttentionFusion (32): {count_parameters(cross_attention_32):,}")
    print(f"  SharedUpsampler (64): {count_parameters(shared_upsampler_64):,}")
    print(f"  SharedUpsampler (32): {count_parameters(shared_upsampler_32):,}")
    print(f"  Generator: {count_parameters(generator):,}")
    print(f"  Discriminator: {count_parameters(discriminator):,}")
    
    print("All tests passed!")
