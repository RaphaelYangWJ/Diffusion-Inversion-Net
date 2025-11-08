import torch
import torch.nn as nn
import torch.nn.functional as F
from models.model import UNet

class ConditionalDDPM(nn.Module):

    def __init__(
            self,
            unet: None,
            timesteps: int = 1000,  # diffusion steps
            beta_start: float = 0.0001, # initial value for noise
            beta_end: float = 0.02, # end value for noise
            beta_schedule: str = "linear", # type
            device: str = None
    ):
        super().__init__()
        self.unet = unet
        self.timesteps = timesteps

        # Noise
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        elif beta_schedule == "cosine":
            s = 0.008
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clip(betas, 0.0001, 0.9999).to(device)

        self.alphas = 1.0 - self.betas # diffusion coefficient  α_t = 1 - β_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(device) # ᾱ_t = Πα_i
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0).to(device) # ᾱ_{t-1}

        # params for sampling
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(device) #  √ᾱ_t
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod).to(device) # √(1-ᾱ_t)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas).to(device)  # √(1/α_t)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod).to(device) # σ_t^2

    def q_sample(self, x_start, t, noise=None):
        """Forward -> Add noise at time t"""
        if noise is None:
            noise = torch.randn_like(x_start) # guassian noise

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)

        # Noise add: x_t = √ᾱ_t * x_start + √(1-ᾱ_t) * ε
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def predict_start_from_noise(self, x_t, t, noise):
        """Predict x_0 X_t"""
        sqrt_recip_alphas_cumprod = (1 / self.sqrt_alphas_cumprod[t]).reshape(-1, 1, 1, 1)
        sqrt_recipm1_alphas_cumprod = (self.sqrt_one_minus_alphas_cumprod[t] / self.sqrt_alphas_cumprod[t]).reshape(-1,1,1,1)

        # x_0 = (x_t - √(1-ᾱ_t)*ε) / √ᾱ_t
        return sqrt_recip_alphas_cumprod * x_t - sqrt_recipm1_alphas_cumprod * noise

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        compute Posterior distribution q(x_{t-1}|x_t, x_0) mean and variance
        given x_0, x_t, get the distribution

        """
        posterior_mean = (
                self.betas[t].reshape(-1, 1, 1, 1) * torch.sqrt(self.alphas_cumprod_prev[t]).reshape(-1, 1, 1, 1) / (
                    1.0 - self.alphas_cumprod[t]).reshape(-1, 1, 1, 1) * x_start +
                torch.sqrt(self.alphas[t]).reshape(-1, 1, 1, 1) * (1.0 - self.alphas_cumprod_prev[t]).reshape(-1, 1, 1,
                                                                                                              1) / (
                            1.0 - self.alphas_cumprod[t]).reshape(-1, 1, 1, 1) * x_t
        )
        posterior_variance = self.posterior_variance[t].reshape(-1, 1, 1, 1)
        return posterior_mean, posterior_variance

    def p_mean_variance(self, x, t, res_dx=None, channel_dx=None, attention_dx=None, guidance_scale=1.0):
        """Predict mean and variance with classifier-free guidance after denoising"""
        if guidance_scale != 1.0 and res_dx is not None:
            # Classifier-free: predict condition and uncon noise
            # U-Net: predict the noises here *** key ***
            cond_noise = self.unet(x, t, res_dx, channel_dx, attention_dx)  # conditional predict
            uncond_noise = self.unet(x, t, torch.zeros_like(res_dx), torch.zeros_like(channel_dx), torch.zeros_like(attention_dx))   # Uncon predict
            # Guide
            noise_pred = uncond_noise + guidance_scale * (cond_noise - uncond_noise) # get the overall noise after guide
        else:
            # normally predict
            noise_pred = self.unet(x, t, res_dx, channel_dx, attention_dx)

        # get x_0 based on x_t and noise predicted by U-Net
        x_start = self.predict_start_from_noise(x, t, noise_pred)
        x_start = torch.clamp(x_start, -1.0, 1.0)

        # get the mean, variance
        model_mean, posterior_variance = self.q_posterior_mean_variance(x_start, x, t)
        return model_mean, posterior_variance, x_start

    @torch.no_grad()
    def p_sample(self, x, t, res_dx=None, channel_dx=None, attention_dx=None, guidance_scale=1.0):
        """single step denoising"""
        model_mean, model_variance, _ = self.p_mean_variance(x, t, res_dx, channel_dx, attention_dx, guidance_scale) # get mean and var after denoising
        noise = torch.randn_like(x)
        # no noise added for last step
        nonzero_mask = ((t != 0).float().reshape(-1, *([1] * (len(x.shape) - 1))))
        return model_mean + nonzero_mask * torch.sqrt(model_variance) * noise # compute x_{t-1}

    @torch.no_grad()
    def sample(self, shape, res_dx=None, channel_dx=None, attention_dx=None, guidance_scale=1.0, device="cuda", ):
        """generate sample"""
        img = torch.randn(shape, device=device)  # Noises

        # denoise
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, res_dx, channel_dx, attention_dx, guidance_scale)  # denoising step by steps

        return img  # generate image

    def training_loss(self, x_start, res_dx=None, channel_dx=None, attention_dx=None, noise=None, is_training=True,
                      is_hard_data=False, hard_data = None, mask_matrix = None):
        """functions loss"""
        # 1. create a random noise
        if noise is None:
            noise = torch.randn_like(x_start)

        # 2. add noise randomly between 1-1000 steps
        t = torch.randint(0, self.timesteps, (x_start.shape[0],), device=x_start.device).long()
        x_noisy = self.q_sample(x_start, t, noise)

        # 3. 10% 使用unconditional cfg
        if is_training and any([res_dx is not None, channel_dx is not None, attention_dx is not None]):
            mask = torch.rand(x_start.shape[0], device=x_start.device) < 0.1 # 10%无条件

            if res_dx is not None:
                expand_dims = (mask.shape[0], 1)  # [10, 1, 1]
                mask_expanded = mask.view(expand_dims).expand_as(res_dx)
                res_dx = torch.where(mask_expanded,
                                torch.zeros_like(res_dx),
                                res_dx)
            if channel_dx is not None:
                expand_dims = (mask.shape[0], 1, 1, 1)  # [10, 1, 1]
                mask_expanded = mask.view(expand_dims).expand_as(channel_dx)
                channel_dx = torch.where(mask_expanded,
                                torch.zeros_like(channel_dx),
                                channel_dx)
            if attention_dx is not None:
                expand_dims = (mask.shape[0], 1)  # [10, 1, 1]
                mask_expanded = mask.view(expand_dims).expand_as(attention_dx)
                attention_dx = torch.where(mask_expanded,
                                torch.zeros_like(attention_dx),
                                attention_dx)

        # 4. compute noise predicted
        noise_pred = self.unet(x_noisy, t, res_dx, channel_dx, attention_dx)

        # compute loss
        main_loss = F.mse_loss(noise_pred, noise)

        # 5. hard data loss
        if is_hard_data == True:
            x0_pred = self.predict_start_from_noise(x_noisy, t, noise_pred)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            hard_data_loss = F.mse_loss(x0_pred * mask_matrix, hard_data * mask_matrix)
            
            return main_loss + 0.3 * hard_data_loss # add loss

        else:
            return main_loss
