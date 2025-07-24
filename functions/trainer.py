import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm
from models.ddpm import ConditionalDDPM


# *** pending ***




class DDPMTrainer:
    def __init__(
            self,
            model: ConditionalDDPM,
            dataset: torch.utils.data.Dataset,
            val_dataset: torch.utils.data.Dataset = None,
            batch_size: int = 32,
            lr: float = 1e-4,
            num_epochs: int = 100,
            device: str = "cuda",
            log_dir: str = "logs",
            checkpoint_dir: str = "checkpoints",
    ):
        self.model = model.to(device)
        self.device = device
        self.num_epochs = num_epochs
        self.batch_size = batch_size

        # Dataloader






        self.train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size) if val_dataset else None

        # 优化器
        self.optimizer = Adam(self.model.parameters(), lr=lr)

        # 日志和保存
        self.writer = SummaryWriter(log_dir)
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 训练状态
        self.current_epoch = 0
        self.best_val_loss = float('inf')

    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for batch in progress_bar:
            # 假设 batch 是字典，包含 'data' 和可选的 'labels'（流体观测值）
            x = batch['data'].to(self.device)  # 输入数据 [B, C, H, W]
            labels = batch.get('labels', None)  # 条件（如压力值）[B, ...]
            if labels is not None:
                labels = labels.to(self.device)

            # 清零梯度
            self.optimizer.zero_grad()

            # 计算损失（ConditionalDDPM.training_loss 已处理随机条件遮蔽）
            loss = self.model.training_loss(x, class_labels=labels)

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
            for batch in tqdm(self.val_loader, desc="Validating"):
                x = batch['data'].to(self.device)
                labels = batch.get('labels', None)
                if labels is not None:
                    labels = labels.to(self.device)

                loss = self.model.training_loss(x, class_labels=labels)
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