import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple



class SinusoidalPositionEmbedding(nn.Module):
    """
    Convert discrete timestamps to sinusoidal position embedding;
    used in U-Net Timestamps embeddins to get time_embed
    - Input: [1,2,3,4,....,1000]; dim = 4
    - Output: [[0.8415, 0.0002, 0.5403, 1.0],   # t=1 embeddings
               [0.9093, 0.0004, -0.4161, 1.0]   # t=2 embeddings
               ....]
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device # input: discrete timestamps [1,2,3,4,....,1000]
        half_dim = self.dim // 2 # compute half for sin and cos
        embeddings = math.log(10000) / (half_dim - 1) # compute scale factor
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings # time embeddings output


class AttentionBlock(nn.Module):
    """
    Multi-head attention block
    used in each resolution step (upsample, middle, downsample)
    - Input: (2, 64, 32, 32)，num_heads=8
    - Output: (2, 64, 32, 32)

    """

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels # channels volumes
        self.num_heads = num_heads # head numbers
        self.head_dim = channels // num_heads # each head's dim




        self.norm = nn.GroupNorm(32, channels) # normalization
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1) # generate Q, K, V by convolution
        self.to_out = nn.Conv2d(channels, channels, 1) # output

    def forward(self, x):
        b, c, h, w = x.shape # get input shape
        residual = x # store input

        x = self.norm(x) # normalize the input image
        qkv = self.to_qkv(x) # get Q, K, V
        q, k, v = qkv.chunk(3, dim=1) # separate 3 arrays: Q, K, V

        # Reshape for multi-head attention
        q = q.reshape(b, self.num_heads, self.head_dim, h * w)
        k = k.reshape(b, self.num_heads, self.head_dim, h * w)
        v = v.reshape(b, self.num_heads, self.head_dim, h * w)

        # Attention computation
        scale = self.head_dim ** -0.5
        attn = torch.einsum('bhdi,bhdj->bhij', q, k) * scale # compute the product of q * k
        attn = attn.softmax(dim=-1)

        out = torch.einsum('bhij,bhdj->bhdi', attn, v)  # (b, num_heads, head_dim, h*w)
        out = out.reshape(b, c, h, w)

        out = self.to_out(out) # 1*1 convolution
        return out + residual # residual connection


class ResBlock(nn.Module):
    """
    ResBlock with time and conditional embeddings
    used in each resolution step (upsample, middle, downsample)
    - Input: (2, 64, 32, 32)（batch=2, in_channels=64, height=32, width=32, out_channels=128，time_emb_dim=256，cond_emb_dim=512)
    - Output: (2, 128, 32, 32)

    """

    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int,
                 cond_emb_dim: int = None, dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels # input channels
        self.out_channels = out_channels # output channels

        self.norm1 = nn.GroupNorm(32, in_channels) # normalization
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)


        # Condition inject
        self.cond_linear = nn.Linear(cond_emb_dim, out_channels*2)

        # Time
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        ) # pass through MLP for time embeddings


        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        if in_channels != out_channels: # adjust channels for input and output
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, time_emb, cond_emb=None):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # 时间嵌入
        h += self.time_mlp(time_emb)[:, :, None, None]

        # 条件嵌入
        if cond_emb is not None:
            cond = cond_emb.squeeze(1)
            cond = self.cond_linear(cond)
            scale, shift = cond.chunk(2,dim=1)
            h = h * scale[:,:,None,None]+shift[:, :, None, None]

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.shortcut(x) # residual connection


class UNet(nn.Module):
    """
    U-Net with Attention
    """

    def __init__(
            self,
            in_channels: int = 1, # image channels
            model_channels: int = 128, # channel num
            out_channels: int = 3, # output channels (should equal to in_channels)
            num_res_blocks: int = 2, # resnet block volumes for each resolution
            attention_resolutions: Tuple[int, ...] = (16, 8), # attention when resolution at XX
            dropout: float = 0.1, # dropout rate
            channel_mult: Tuple[int, ...] = (1, 2, 4, 8), # channels multipliers for each resolution
            num_classes: int = None, # condition use for classes generations
            num_heads: int = 8, # num of heads
            res_cond_embed: int = 150, # res embed channels
            img_cond_embed: int = 6, # img concat embed dim
            img_cond_conv_dim_req: int = 1 # required conv output dim for cond img
    ):
        super().__init__()
        self.in_channels = in_channels + img_cond_conv_dim_req
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.res_cond_embed = res_cond_embed # 残差注入
        self.img_cond_embed = img_cond_embed # 条件直接拼接图像


        # Image Condition Embeddings
        self.img_cond_conv = nn.Conv2d(self.img_cond_embed, img_cond_conv_dim_req, kernel_size=1)

        # Time Embeddings
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(model_channels), # generate time embeddings
            nn.Linear(model_channels, time_embed_dim), # increase 4 times dims
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # # Class (Condition) Embeddings - Classifier-free guide
        if num_classes is not None:
            self.class_embed = nn.Embedding(num_classes + 1, time_embed_dim)  # +1 for unconditional class

        # Projection (in_channels -> model channels)
        self.input_blocks = nn.ModuleList([
            nn.Conv2d(self.in_channels, model_channels, 3, padding=1)
        ])

        # Downsamples
        input_block_chans = [model_channels] # store the channel size for each resolution for skip connections in upsamples
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult): # [1,2,4,8]
            for _ in range(num_res_blocks): # res block connections ***change point***
                layers = [ResBlock(
                    ch, mult * model_channels, time_embed_dim,
                    self.res_cond_embed, dropout
                )]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads)) # attention insert
                self.input_blocks.append(nn.Sequential(*layers))
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1: # last layer does not need donwsample
                self.input_blocks.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                input_block_chans.append(ch)
                ds *= 2

        # Middle Blocks (Residual + Attention + Residual)
        self.middle_block = nn.Sequential(
            ResBlock(ch, ch, time_embed_dim,
                     self.res_cond_embed, dropout),
            AttentionBlock(ch, num_heads),
            ResBlock(ch, ch, time_embed_dim,
                     self.res_cond_embed, dropout),
        )

        # Upsamples
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]: # inverse
            for i in range(num_res_blocks + 1):
                layers = [ResBlock(
                    ch + input_block_chans.pop(), # skip connection
                    mult * model_channels,
                    time_embed_dim,
                    self.res_cond_embed,
                    dropout
                )]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))
                if level and i == num_res_blocks:
                    layers.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))
                    ds //= 2
                self.output_blocks.append(nn.Sequential(*layers))

        # Project to out_channels
        self.out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
        )

    def forward(self, x, timesteps, class_labels=None, cond_dx=None, img_cond=None):
        """
        Forward
        - Inpout: Image [B, C, H, W]
        - timesteps: timestamp [B]
        - class_labels: condition [B], None represents unconditional
        """
        # Time Embeddings
        t_emb = self.time_embed(timesteps)

        # Condition Embedding (num_class)
        # if self.num_classes is not None:
        #     if class_labels is None:
        #         # No condition
        #         class_labels = torch.full((x.shape[0],), self.num_classes,
        #                                   device=x.device, dtype=torch.long)
        #     c_emb = self.class_embed(class_labels)
        # else:
        #     c_emb = None

        if img_cond is not None:
            img_cond = self.img_cond_conv(img_cond)
            x = torch.concat([x,img_cond], dim=1)

        # Downsample
        hs = []
        h = x
        for module in self.input_blocks:
            if isinstance(module, nn.Sequential):
                for layer in module:
                    if isinstance(layer, ResBlock):
                        h = layer(h, t_emb, cond_dx)
                    else:
                        h = layer(h)
            else:
                h = module(h)
            hs.append(h)

        # Middle Block
        for layer in self.middle_block:
            if isinstance(layer, ResBlock):
                h = layer(h, t_emb, cond_dx)
            else:
                h = layer(h)

        # Upsample
        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            for layer in module:
                if isinstance(layer, ResBlock):
                    h = layer(h, t_emb, cond_dx)
                else:
                    h = layer(h)

        return self.out(h)