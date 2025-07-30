import torch
import torch.nn as nn
import torch.nn.functional as F
from models.model import UNet

class ConditionalDDPM(nn.Module):

    def __init__(
            self,
            con_unet: None,
            uncon_unet: None,
            timesteps: int = 1000,  # diffusion steps
            beta_start: float = 0.0001, # initial value for noise
            beta_end: float = 0.02, # end value for noise
            beta_schedule: str = "linear", # type
            device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.con_unet = con_unet
        self.uncon_unet = uncon_unet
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

    def p_mean_variance(self, x, t, class_labels=None, cond_dx=None, img_cond=None, guidance_scale=1.0):
        """Predict mean and variance with classifier-free guidance after denoising"""
        if guidance_scale != 1.0 and class_labels is not None:
            # Classifier-free: predict condition and uncon noise
            # U-Net: predict the noises here *** key ***
            cond_noise = self.con_unet(x, t, class_labels, cond_dx, img_cond)  # conditional predict
            uncond_noise = self.uncon_unet(x, t, None, None, None)  # Uncon predict
            # Guide
            noise_pred = uncond_noise + guidance_scale * (cond_noise - uncond_noise) # get the overall noise after guide
        else:
            # normally predict
            noise_pred = self.con_unet(x, t, class_labels, cond_dx, img_cond)

        # get x_0 based on x_t and noise predicted by U-Net
        x_start = self.predict_start_from_noise(x, t, noise_pred)
        x_start = torch.clamp(x_start, -1.0, 1.0)

        # get the mean, variance
        model_mean, posterior_variance = self.q_posterior_mean_variance(x_start, x, t)
        return model_mean, posterior_variance, x_start

    @torch.no_grad()
    def p_sample(self, x, t, class_labels=None, guidance_scale=1.0):
        """single step denoising"""
        model_mean, model_variance, _ = self.p_mean_variance(x, t, class_labels, guidance_scale) # get mean and var after denoising
        noise = torch.randn_like(x)
        # no noise added for last step
        nonzero_mask = ((t != 0).float().reshape(-1, *([1] * (len(x.shape) - 1))))
        return model_mean + nonzero_mask * torch.sqrt(model_variance) * noise # compute x_{t-1}

    @torch.no_grad()
    def sample(self, shape, class_labels=None, guidance_scale=1.0, device="cuda"):
        """generate sample"""
        img = torch.randn(shape, device=device)  # Noises

        for i in reversed(range(0, self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            img = self.p_sample(img, t, class_labels, guidance_scale)  # denoising step by steps

        return img  # generate image

    def training_loss(self, x_start, class_labels=None, cond_dx=None, img_cond=None, noise=None):
        """training loss"""
        if noise is None:
            noise = torch.randn_like(x_start)

        t = torch.randint(0, self.timesteps, (x_start.shape[0],), device=x_start.device).long()
        x_noisy = self.q_sample(x_start, t, noise)

        if (class_labels is None) and (cond_dx is None) and (img_cond is None):
            # Random occlusion conditions are used for classifier-free guided training
            if class_labels is not None and self.training:
                # 10% chance of using unconditional generation
                mask = torch.rand(x_start.shape[0], device=x_start.device) > 0.1
                class_labels = torch.where(mask, class_labels,
                                           torch.full_like(class_labels, self.uncon_unet.num_classes))
            noise_pred = self.uncon_unet(x_noisy, t, class_labels, cond_dx, img_cond)
            return F.mse_loss(noise_pred, noise)
        else:
            # Random occlusion conditions are used for classifier-free guided training
            if class_labels is not None and self.training:
                # 10% chance of using unconditional generation
                mask = torch.rand(x_start.shape[0], device=x_start.device) > 0.1
                class_labels = torch.where(mask, class_labels,
                                           torch.full_like(class_labels, self.con_unet.num_classes))
            noise_pred = self.con_unet(x_noisy, t, class_labels, cond_dx, img_cond)
            return F.mse_loss(noise_pred, noise)


