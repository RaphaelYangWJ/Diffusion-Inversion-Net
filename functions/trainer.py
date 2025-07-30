import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm
from models.ddpm import ConditionalDDPM
from models.model import UNet
from functions.data import dataloader_create
from datetime import datetime




class DDPMTrainer:
    def __init__(self,args):

        # training params
        self.device = args.device
        self.batch_size = args.batch_size
        self.lr = args.lr
        self.num_epochs = args.num_epochs

        # unet params
        self.in_channels = args.in_channels
        self.model_channels = args.model_channels
        self.out_channels = args.out_channels
        self.num_res_blocks = args.num_res_blocks
        self.num_classes = args.num_classes
        self.num_heads = args.num_heads
        self.res_cond_embed = args.res_cond_embed
        self.img_cond_embed = args.img_cond_embed
        self.img_cond_conv_dim_req = args.img_cond_conv_dim_req
        self.time_stamps = args.time_stamps

        # dataset_path
        self.train_set_dir = args.train_set_dir
        self.val_set_dir = args.val_set_dir


        # prepare output folder
        running_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        self.log_dir = f"output/{running_time}/logs"
        self.checkpoint_dir = f"output/{running_time}/checkpoints"


        # Base Model: U-Net
        self.con_unet = UNet(
            in_channels = self.in_channels,  # pic channels
            model_channels = self.model_channels,  # basic channels
            out_channels = self.out_channels,  # output channels
            num_res_blocks = self.num_res_blocks,  # num of res block for each step
            attention_resolutions = (32, 16, 8),  # Attn insertion at: 32x32, 16x16, 8x8
            channel_mult = (1, 2, 4, 8),  # channel multipliers
            num_classes = self.num_classes,  # Classifier
            num_heads = self.num_heads,  # num of heads
            res_cond_embed = self.res_cond_embed,
            img_cond_embed = self.img_cond_embed,
            img_cond_conv_dim_req = self.img_cond_conv_dim_req,
        ).to(self.device)

        # Base Model: U-Net
        self.uncon_unet = UNet(
            in_channels = self.in_channels,  # pic channels
            model_channels = self.model_channels,  # basic channels
            out_channels = self.out_channels,  # output channels
            num_res_blocks = self.num_res_blocks,  # num of res block for each step
            attention_resolutions = (32, 16, 8),  # Attn insertion at: 32x32, 16x16, 8x8
            channel_mult = (1, 2, 4, 8),  # channel multipliers
            num_classes = self.num_classes,  # Classifier
            num_heads = self.num_heads,  # num of heads
            res_cond_embed = self.res_cond_embed,
            img_cond_embed = self.img_cond_embed,
            img_cond_conv_dim_req = 0,
        ).to(self.device)

        # Conditional DDPM
        self.model = ConditionalDDPM(
            con_unet=self.con_unet,
            uncon_unet=self.uncon_unet,
            timesteps=self.time_stamps,
            beta_schedule="cosine",
            device=self.device,
        ).to(self.device)



        # Dataloader
        self.train_loader = dataloader_create(
                            x_path = f"{self.train_set_dir}/input_x.npy",
                            y_path = f"{self.train_set_dir}/y1.mat",
                            y_coordinates = f"{self.train_set_dir}/observation_coordinates.txt",
                            batch_size = self.batch_size,)

        if self.val_set_dir is not None:
            self.val_loader = dataloader_create(
                                x_path = f"{self.val_set_dir}/input_x.npy",
                                y_path = f"{self.val_set_dir}/y1.mat",
                                y_coordinates = f"{self.val_set_dir}/observation_coordinates.txt",
                                batch_size = self.batch_size,)

        # 优化器
        self.optimizer = Adam(self.model.parameters(), lr=self.lr)

        # 日志和保存
        self.writer = SummaryWriter(self.log_dir)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 训练状态
        self.current_epoch = 0
        self.best_val_loss = float('inf')

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for input_x, cond, raw in progress_bar:

            x = input_x.to(self.device)
            img_cond = torch.cat([cond[0], cond[1]], dim=1).to(self.device)
            res_cond = cond[2].to(self.device)

            # 清零梯度
            self.optimizer.zero_grad()

            # 计算损失（ConditionalDDPM.training_loss 已处理随机条件遮蔽）
            loss = self.model.training_loss(x, None, res_cond, img_cond)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            # 记录
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / len(self.train_loader)
        self.writer.add_scalar("Loss/train", avg_loss, self.current_epoch)
        return avg_loss

    def validate(self):
        if not self.val_loader:
            return None

        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for input_x, cond, raw in tqdm(self.val_loader, desc="Validating"):

                x = input_x.to(self.device)
                img_cond = torch.cat([cond[0], cond[1]], dim=1).to(self.device)
                res_cond = cond[2].to(self.device)

                loss = self.model.training_loss(x, None, res_cond, img_cond)
                total_loss += loss.item()

        avg_loss = total_loss / len(self.val_loader)
        self.writer.add_scalar("Loss/val", avg_loss, self.current_epoch)
        return avg_loss

    def save_checkpoint(self, is_best=False):
        state = {
            "epoch": self.current_epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
        }

        # 常规保存
        torch.save(state, os.path.join(self.checkpoint_dir, "latest.pth"))

        # 最佳模型保存
        if is_best:
            torch.save(state, os.path.join(self.checkpoint_dir, "best.pth"))

    def train(self):
        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch

            # 训练和验证
            train_loss = self.train_one_epoch()
            val_loss = self.validate() if self.val_loader else None

            # 打印日志
            log_str = f"Epoch {epoch + 1}/{self.num_epochs} | Train Loss: {train_loss:.4f}"
            if val_loss is not None:
                log_str += f" | Val Loss: {val_loss:.4f}"
                # 保存最佳模型
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(is_best=True)
            print(log_str)

            # 定期保存
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint()

        self.writer.close()
        print("Training completed!")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        print(f"Loaded checkpoint from epoch {self.current_epoch}")