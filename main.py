import torch
import argparse
from functions.trainer import DDPMTrainer


# Training Params Parser
def parse_args():
    parser = argparse.ArgumentParser(description="Water_Research_Conditional")
    # === functions params
    # multiple gpu - if single GPU, then only 0
    parser.add_argument("--device", type=int, default=torch.cuda.device_count(), help="GPU识别")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--num_epochs", type=int, default=500, help="Epochs")
    # === DDPM params
    parser.add_argument("--num_res_blocks", type=int, default=2, help="每个分辨率层的残差块数量（默认：2）")
    parser.add_argument("--dropout", type=int, default=0.1, help="神经元沉默比例")
    parser.add_argument("--num_heads", type=int, default=8, help="注意力头的数量（默认：4）")
    parser.add_argument("--res_dx", type=bool, default=True,  help="残差嵌入序列长度")
    parser.add_argument("--channel_dx", type=bool, default=True, help="通道嵌入维度")
    parser.add_argument("--attention_dx", type=bool, default=True, help="注意力嵌入维度")
    parser.add_argument("--time_stamps", type=int, default=1000,  help="扩散过程的时间步数（默认：1000）")
    # === Dataset params
    parser.add_argument("--data_type", type=str, default="Gaussian", help="指定数据集类型, Gaussian;TI")
    parser.add_argument("--hard_data", type=bool, default=True, help="是否注入Hard Data作为引导条件")
    parser.add_argument("--num_workers", type=int, default=4, help="数据读取并行数量")
    parser.add_argument("--shuffle", type=bool, default=True, help="是否打乱数据")
    parser.add_argument("--train_size", type=int, default=5000, help="训练集数据量")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    trainer = DDPMTrainer(args=parse_args())
    # trainer.load_checkpoint("output/2025-08-09-22-21-37/checkpoints/best.pt")
    # trainer.train_one_epoch()
    trainer.train()