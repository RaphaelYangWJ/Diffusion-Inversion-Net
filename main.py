from functions.trainer import DDPMTrainer
import torch
import argparse





# Training Params Parser
def parse_args():
    parser = argparse.ArgumentParser(description="Water_Research_Conditional")
    # === training params
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="training device")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--num_epochs", type=int, default=10, help="Epochs")
    # === DDPM params
    parser.add_argument("--in_channels", type=int, default=1, help="输入图像的通道数（默认：1）")
    parser.add_argument("--model_channels", type=int, default=128, help="模型基础通道数（默认：128）")
    parser.add_argument("--out_channels", type=int, default=1,  help="输出图像的通道数（默认：1）")
    parser.add_argument("--num_res_blocks", type=int, default=2, help="每个分辨率层的残差块数量（默认：2）")
    parser.add_argument("--num_heads", type=int, default=8, help="注意力头的数量（默认：4）")
    parser.add_argument("--num_classes", type=int, default=None, help="类别条件数量（默认：None，无条件）")
    parser.add_argument("--res_cond_embed", type=int, default=150,  help="条件嵌入的维度（默认：150）")
    parser.add_argument("--img_cond_embed", type=int, default=6, help="是否使用图像条件嵌入（默认：False）")
    parser.add_argument("--img_cond_conv_dim_req", type=int, default=1, help="图像条件卷积的维度要求（默认：64）")
    parser.add_argument("--time_stamps", type=int, default=1000,  help="扩散过程的时间步数（默认：1000）")
    # === Dataset params
    parser.add_argument("--train_set_dir", type=str, default="dataset/trainset", help="训练集目录路径（必须指定）")
    parser.add_argument("--val_set_dir", type=str, default=None, help="验证集目录路径（默认：None）")

    args = parser.parse_args()
    return args


# main access
if __name__ == "__main__":
    trainer = DDPMTrainer(args=parse_args())
    trainer.train_one_epoch()