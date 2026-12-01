"""
Including U-Net generator and PatchGAN discriminator
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import List


class ChannelAttention(nn.Module):
    
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        return x * out


class CBAM(nn.Module):
    
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class UNetBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, normalize=True, dropout=0.0, down=True, use_attention=False):
        super(UNetBlock, self).__init__()
        
        layers = []
        
        if down:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False))
        else:
            layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False))
        
        if normalize:
            layers.append(nn.InstanceNorm2d(out_channels))
        
        layers.append(nn.LeakyReLU(0.2, inplace=True) if down else nn.ReLU(inplace=True))
        
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        self.model = nn.Sequential(*layers)
        
        self.use_attention = use_attention
        if use_attention:
            self.attention = CBAM(out_channels)
    
    def forward(self, x):
        x = self.model(x)
        if self.use_attention:
            x = self.attention(x)
        return x


class UNetGenerator(nn.Module):
    
    def __init__(self, in_channels=1, out_channels=1, features=64, use_attention=False):
        super(UNetGenerator, self).__init__()
        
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
    
    def forward(self, x):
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
        
        output = self.final(u7)
        
        return output


class PatchGANDiscriminator(nn.Module):
    
    def __init__(self, in_channels=2, features=64):
        super(PatchGANDiscriminator, self).__init__()
        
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


class Pix2PixModel(nn.Module):
    
    def __init__(self, in_channels=1, out_channels=1, features=64):
        super(Pix2PixModel, self).__init__()
        
        self.generator = UNetGenerator(in_channels, out_channels, features)
        self.discriminator = PatchGANDiscriminator(in_channels + out_channels, features)
    
    def forward(self, ct):
        return self.generator(ct)


class GANLoss(nn.Module):
    
    def __init__(self, use_lsgan=True):
        super(GANLoss, self).__init__()
        
        self.use_lsgan = use_lsgan
        
        if use_lsgan:
            self.loss = nn.MSELoss()
        else:
            self.loss = nn.BCELoss()
    
    def forward(self, prediction, target_is_real):
        if target_is_real:
            target = torch.ones_like(prediction)
        else:
            target = torch.zeros_like(prediction)
        
        return self.loss(prediction, target)


class VGGPerceptualLoss(nn.Module):
    
    def __init__(self, layers: List[str] = None, device='cuda'):
        super(VGGPerceptualLoss, self).__init__()
        
        if layers is None:
            layers = ['relu1_2', 'relu2_2', 'relu3_4', 'relu4_4']
        
        self.layers = layers
        
        vgg = models.vgg19(pretrained=True).features
        
        self.layer_name_mapping = {
            'relu1_1': 1, 'relu1_2': 3,
            'relu2_1': 6, 'relu2_2': 8,
            'relu3_1': 11, 'relu3_2': 13, 'relu3_3': 15, 'relu3_4': 17,
            'relu4_1': 20, 'relu4_2': 22, 'relu4_3': 24, 'relu4_4': 26,
            'relu5_1': 29, 'relu5_2': 31, 'relu5_3': 33, 'relu5_4': 35
        }
        
        self.slices = nn.ModuleList()
        for layer_name in layers:
            layer_idx = self.layer_name_mapping[layer_name]
            self.slices.append(vgg[:layer_idx + 1])
        
        for param in self.parameters():
            param.requires_grad = False
        
        self.to(device)
        self.eval()
        
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    
    def forward(self, generated, target):
        generated = (generated + 1) / 2
        target = (target + 1) / 2
        
        generated = generated.repeat(1, 3, 1, 1)
        target = target.repeat(1, 3, 1, 1)
        
        generated = (generated - self.mean) / self.std
        target = (target - self.mean) / self.std
        
        loss = 0.0
        for slice_model in self.slices:
            gen_feat = slice_model(generated)
            target_feat = slice_model(target)
            loss += F.l1_loss(gen_feat, target_feat)
        
        return loss / len(self.slices)


class SSIMLoss(nn.Module):
    
    def __init__(self, window_size=11):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.channel = 1
        self.window = self._create_window(window_size, self.channel)
    
    def _gaussian(self, window_size, sigma):
        gauss = torch.Tensor([
            torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()
    
    def _create_window(self, window_size, channel):
        _1D_window = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = self._create_window(self.window_size, channel)
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            self.window = window
            self.channel = channel
        
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return 1 - ssim_map.mean()


class GradientLoss(nn.Module):
    
    def __init__(self, use_multiscale=True):
        super(GradientLoss, self).__init__()
        
        self.use_multiscale = use_multiscale
        
        self.sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                                    dtype=torch.float32).view(1, 1, 3, 3)
        self.sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                                    dtype=torch.float32).view(1, 1, 3, 3)
        
        self.laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], 
                                      dtype=torch.float32).view(1, 1, 3, 3)
        
        self.scharr_x = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], 
                                     dtype=torch.float32).view(1, 1, 3, 3)
        self.scharr_y = torch.tensor([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], 
                                     dtype=torch.float32).view(1, 1, 3, 3)
    
    def _ensure_device(self, tensor):
        if tensor.is_cuda:
            device = tensor.get_device()
            self.sobel_x = self.sobel_x.cuda(device)
            self.sobel_y = self.sobel_y.cuda(device)
            self.laplacian = self.laplacian.cuda(device)
            self.scharr_x = self.scharr_x.cuda(device)
            self.scharr_y = self.scharr_y.cuda(device)
    
    def forward(self, generated, target):
        self._ensure_device(generated)
        
        total_loss = 0.0
        
        gen_grad_x = F.conv2d(generated, self.sobel_x, padding=1)
        gen_grad_y = F.conv2d(generated, self.sobel_y, padding=1)
        target_grad_x = F.conv2d(target, self.sobel_x, padding=1)
        target_grad_y = F.conv2d(target, self.sobel_y, padding=1)
        
        sobel_loss = F.l1_loss(gen_grad_x, target_grad_x) + F.l1_loss(gen_grad_y, target_grad_y)
        total_loss += sobel_loss
        
        gen_laplacian = F.conv2d(generated, self.laplacian, padding=1)
        target_laplacian = F.conv2d(target, self.laplacian, padding=1)
        laplacian_loss = F.l1_loss(gen_laplacian, target_laplacian)
        total_loss += laplacian_loss * 0.5
        
        gen_magnitude = torch.sqrt(gen_grad_x ** 2 + gen_grad_y ** 2 + 1e-8)
        target_magnitude = torch.sqrt(target_grad_x ** 2 + target_grad_y ** 2 + 1e-8)
        magnitude_loss = F.l1_loss(gen_magnitude, target_magnitude)
        total_loss += magnitude_loss * 0.8
        
        if self.use_multiscale:
            for scale in [2, 4]:
                gen_scaled = F.avg_pool2d(generated, scale)
                target_scaled = F.avg_pool2d(target, scale)
                
                gen_grad_x_s = F.conv2d(gen_scaled, self.sobel_x, padding=1)
                gen_grad_y_s = F.conv2d(gen_scaled, self.sobel_y, padding=1)
                target_grad_x_s = F.conv2d(target_scaled, self.sobel_x, padding=1)
                target_grad_y_s = F.conv2d(target_scaled, self.sobel_y, padding=1)
                
                scale_loss = F.l1_loss(gen_grad_x_s, target_grad_x_s) + F.l1_loss(gen_grad_y_s, target_grad_y_s)
                total_loss += scale_loss * 0.3
        
        return total_loss / (2.3 if self.use_multiscale else 2.3)


class CombinedLoss(nn.Module):
    
    def __init__(self, 
                 lambda_l1=100.0,
                 lambda_perceptual=15.0,
                 lambda_ssim=8.0,
                 lambda_gradient=2.0,
                 use_perceptual=True,
                 use_ssim=True,
                 use_gradient=True,
                 device='cuda'):
        super(CombinedLoss, self).__init__()
        
        self.criterion_l1 = nn.L1Loss()
        self.criterion_gan = GANLoss(use_lsgan=True)
        
        self.use_perceptual = use_perceptual
        self.use_ssim = use_ssim
        self.use_gradient = use_gradient
        
        if use_perceptual:
            self.criterion_perceptual = VGGPerceptualLoss(device=device)
        
        if use_ssim:
            self.criterion_ssim = SSIMLoss()
        
        if use_gradient:
            self.criterion_gradient = GradientLoss()
        
        self.lambda_l1 = lambda_l1
        self.lambda_perceptual = lambda_perceptual
        self.lambda_ssim = lambda_ssim
        self.lambda_gradient = lambda_gradient
    
    def compute_generator_loss(self, fake_pred, generated, target):
        losses = {}
        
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
        
        losses['total'] = total_loss
        
        return total_loss, losses
    
    def compute_discriminator_loss(self, real_pred, fake_pred):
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
    
    generator = UNetGenerator(in_channels=1, out_channels=1, features=64).to(device)
    discriminator = PatchGANDiscriminator(in_channels=2, features=64).to(device)
    
    initialize_weights(generator)
    initialize_weights(discriminator)
    
    ct_input = torch.randn(1, 1, 256, 256).to(device)
    
    pet_output = generator(ct_input)
    print(f"Generator output shape: {pet_output.shape}")
    
    disc_output = discriminator(ct_input, pet_output)
    print(f"Discriminator output shape: {disc_output.shape}")
    
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Generator parameters: {count_parameters(generator):,}")
    print(f"Discriminator parameters: {count_parameters(discriminator):,}")
