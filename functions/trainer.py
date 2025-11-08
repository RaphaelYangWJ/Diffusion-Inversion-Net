import os
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.optim import Adam
from models.model import UNet
from datetime import datetime
from functions.data import dataloader
from models.ddpm import ConditionalDDPM
from torch.utils.tensorboard import SummaryWriter






class DDPMTrainer:


    def __init__(self,args):

        # functions params
        self.device = [i for i in range(args.device)]
        self.batch_size = args.batch_size
        self.lr = args.lr
        self.num_epochs = args.num_epochs


        # unet params
        self.num_res_blocks = args.num_res_blocks
        self.dropout = args.dropout
        self.num_heads = args.num_heads
        self.res_dx = args.res_dx
        self.channel_dx = args.channel_dx
        self.attention_dx = args.attention_dx
        self.time_stamps = args.time_stamps

        # data prep
        self.hard_data = args.hard_data
        self.num_workers = args.num_workers
        self.shuffle = args.shuffle
        self.train_size = args.train_size
        self.trainset_dir = f"dataset/{args.data_type}/water_research_trainset.h5"
        self.testset_dir = f"dataset/{args.data_type}/water_research_testset.h5"
        self.obs_pos_dir = f"dataset/{args.data_type}/obs_pos.txt"
        

        # prepare output folder
        running_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

        # output-folder param added to path
        parts = []
        if self.hard_data:
            parts.append("-hard")
        if self.res_dx:
            parts.append("-res")
        if self.channel_dx:
            parts.append("-channel")
        if self.attention_dx:
            parts.append("-attn")
        parts.append(f"-{self.train_size}" if self.train_size is not None else "-5000")
        param_name = "".join(parts)
        
        self.log_dir = f"output/{args.data_type}-{running_time}{param_name}/logs"
        self.checkpoint_dir = f"output/{args.data_type}-{running_time}{param_name}/checkpoints"

        
        # Dataloader
        self.train_loader, self.norm_params, self.size_params = dataloader(
            data_dir = self.trainset_dir,
            obs_pos_dir = self.obs_pos_dir,
            set_type = "train",
            shuffle = True,
            batch_size = self.batch_size,
            num_workers = self.num_workers,
            norm_params=None,
            is_hard_data = self.hard_data,
            train_size = self.train_size
        )
        print("-> Train dataloader loaded successfully.")

        if self.testset_dir is not None:
            self.test_loader = dataloader(
                data_dir = self.testset_dir,
                obs_pos_dir = self.obs_pos_dir,
                set_type = "test",
                shuffle = True,
                batch_size = self.batch_size,
                num_workers = self.num_workers,
                norm_params = self.norm_params,
                is_hard_data=self.hard_data,
            )
        print("-> Test dataloader loaded successfully.")

        # get in_channels, out_channels, model_channels, res_dx, channel_dx
        self.in_channels = self.size_params["channel_size"]
        self.img_size = self.size_params["img_size"]
        self.out_channels = self.size_params["channel_size"]
        if self.res_dx == True:
            res_dx = self.size_params["res_dx_size"]
        else:
            res_dx = None
        if self.channel_dx == True:
            channel_dx = self.size_params["channel_dx_size"]
            self.in_channels += self.size_params["channel_dx_size"]
        else:
            channel_dx = None
        if self.attention_dx == True:
            attention_dx = self.size_params["res_dx_size"]
        else:
            attention_dx = None
            
        print(" ***** Input Data Dimension *****\n"
              f"# Data (Task) type: {args.data_type}\n"
              f"# image channel size: {self.in_channels}\n"
              f"# image size: {self.img_size}\n"
              f"# resblock condition size: {res_dx}\n"
              f"# channel condition size: {channel_dx}\n"
              f"# attention condition size: {attention_dx}\n")


        # Base Model: U-Net
        self.unet = UNet(
            in_channels = self.in_channels, # channel size
            img_size = self.img_size,  # pic size
            out_channels = self.out_channels,  # output channels
            num_res_blocks = self.num_res_blocks,  # num of res block for each step
            attention_resolutions = (32, 16, 8),  # Attn insertion at: 32x32, 16x16, 8x8
            dropout = self.dropout,
            channel_mult = (1, 2, 4, 8),  # channel multipliers
            num_heads = self.num_heads,  # num of heads
            res_dx = res_dx,
            channel_dx = channel_dx,
            attention_dx = attention_dx
        )
        print("-> U-Net loaded successfully.")

        # Conditional DDPM
        self.model = ConditionalDDPM(
            unet = self.unet,
            timesteps=self.time_stamps,
            beta_schedule="cosine",
            device=self.device[0],
        )
        print("-> DDPM loaded successfully.")

        if len(self.device) > 1 and (torch.cuda.device_count() > 0):
            self.unet = nn.DataParallel(self.unet, device_ids=self.device)
            self.model = nn.DataParallel(self.model, device_ids=self.device)
            print(f"Multiple GPU used: {torch.cuda.device_count()}")
        # load to GPU
        self.unet = self.unet.cuda(self.device[0])
        self.model = self.model.cuda(self.device[0])



        # 优化器
        self.optimizer = Adam(self.model.parameters(), lr=self.lr)

        # 日志和保存
        self.writer = SummaryWriter(self.log_dir)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 训练状态
        self.current_epoch = 0
        self.best_test_loss = float('inf')


    def train_one_epoch(self):
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for inputs in progress_bar:
            # 加载到device
            target = inputs["target"].to(self.device[0])
            # condition:
            if self.channel_dx == True:
                channel_dx = inputs["channel_dx"].to(self.device[0])
            else:
                channel_dx = None
            if self.res_dx == True:
                res_dx = inputs["res_dx"].to(self.device[0])
            else:
                res_dx = None   
            if self.attention_dx == True:
                attention_dx = inputs["res_dx"].to(self.device[0])
            else:
                attention_dx = None   
            if self.hard_data:
                hard_data = inputs["hard_data"].to(self.device[0])
                mask_matrix = inputs["mask_matrix"].to(self.device[0])
            else:
                hard_data = None
                mask_matrix = None

            # 清零梯度
            self.optimizer.zero_grad()

            # 计算损失
            loss = self.model.training_loss(target,
                                            res_dx = res_dx,
                                            channel_dx = channel_dx,
                                            attention_dx = attention_dx,
                                            noise = None,
                                            is_training = True,
                                            is_hard_data = self.hard_data,
                                            hard_data = hard_data,
                                            mask_matrix = mask_matrix)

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
        if not self.test_loader:
            return None

        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for inputs in tqdm(self.test_loader, desc="Validating"):
                # 加载到device
                target = inputs["target"].to(self.device[0])
                # condition:
                if self.channel_dx == True:
                    channel_dx = inputs["channel_dx"].to(self.device[0])
                else:
                    channel_dx = None
                if self.res_dx == True:
                    res_dx = inputs["res_dx"].to(self.device[0])
                else:
                    res_dx = None   
                if self.attention_dx == True:
                    attention_dx = inputs["res_dx"].to(self.device[0])
                else:
                    attention_dx = None   
                if self.hard_data:
                    hard_data = inputs["hard_data"].to(self.device[0])
                    mask_matrix = inputs["mask_matrix"].to(self.device[0])
                else:
                    hard_data = None
                    mask_matrix = None

                loss = self.model.training_loss(target,
                                                res_dx=res_dx,
                                                channel_dx=channel_dx,
                                                attention_dx = attention_dx,
                                                noise=None,
                                                is_training=False,
                                                is_hard_data=self.hard_data,
                                                hard_data=hard_data,
                                                mask_matrix=mask_matrix)
                total_loss += loss.item()

        avg_loss = total_loss / len(self.test_loader)
        self.writer.add_scalar("Loss/val", avg_loss, self.current_epoch)
        return avg_loss


    def save_checkpoint(self, train_loss, test_loss, is_best):
        if is_best:
            torch.save({
                        'epoch': self.num_epochs,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'train_loss': train_loss,
                        'test_loss': test_loss,
                        'norm_params': self.norm_params,
                        'size_params': self.size_params,
                        }, self.checkpoint_dir+"/best.pt")
            print("Checkpoint saved - best.pt")

        else:
            torch.save({
                        'epoch': self.num_epochs,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'train_loss': train_loss,
                        'test_loss': test_loss,
                        'norm_params': self.norm_params,
                        'size_params': self.size_params,
                        }, self.checkpoint_dir+"/latest.pt")
            print("Checkpoint saved - latest.pt")


    def train(self):
        print("-> Training started.")
        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch

            # 训练和验证
            train_loss = self.train_one_epoch()
            test_loss = self.validate() if self.test_loader else None

            # 打印日志
            log_str = f"Epoch {epoch + 1}/{self.num_epochs} | Train Loss: {train_loss:.4f}"
            if test_loss is not None:
                log_str += f" | Test Loss: {test_loss:.4f}"
                # 保存最佳模型
                if test_loss < self.best_test_loss:
                    self.best_test_loss = test_loss
                    self.save_checkpoint(train_loss, test_loss, is_best=True)
            print(log_str)

            # 定期保存
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(train_loss, test_loss, is_best=False)

        self.writer.close()
        print("Training completed.")


    def load_checkpoint(self, path):
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.test_loss = checkpoint["test_loss"]
        self.train_loss = checkpoint["train_loss"]
        self.norm_params = checkpoint["norm_params"]
        self.size_params = checkpoint["size_params"]
        print(f"Loaded checkpoint from epoch {self.current_epoch}")