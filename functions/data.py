import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.io import loadmat


class DiffusionDataset(Dataset):
    def __init__(self, x_dir, y_dir, y_coordinates, apply_log=True, recover_exp=False):
        """
        Args:
            x_path: input_x.npy路径 (128,128,800)
            y_path: input_y.npy路径 (150,800)
            y_coordinates: 观测值采样坐标(txt)
            apply_log: 是否对x数据应用对数变换
            recover_exp: 是否在最后一步恢复指数（用于输出）
        """
        # 变量读取
        self.input_x = np.load(x_dir)
        self.input_y = loadmat(y_dir)["conc_head_Ne"]
        obs_coordinate = open(y_coordinates, "r").read().split("\n")

        # 坐标处理
        self.coordiante = []
        for i in obs_coordinate:
            self.coordiante.append([int(i.split("\t")[0]), int(i.split("\t")[1])])

        # 备份 x变量
        self.source_x = np.transpose(self.input_x.copy(), (2,0,1))
        self.source_x = self.source_x[:, np.newaxis, :, :]

        # In(K) 对数变换
        if apply_log:
            self.input_x = np.log(self.input_x)
            self.x_min, self.x_max = self.input_x.min(), self.input_x.max()
            self.input_y = np.log(self.input_y)
            self.y_min, self.y_max = self.input_y.min(), self.input_y.max()

        # 维度变换
        self.input_x = np.transpose(self.input_x, (2,0,1))
        self.input_x = self.input_x[:, np.newaxis, :, :]
        self.input_y = np.transpose(self.input_y, (1,0))

        # 获取参数
        self.apply_log = apply_log
        self.recover_exp = recover_exp


    def __len__(self):
        return self.input_x.shape[0]


    def __getitem__(self, idx):
        # X变量处理
        x = self.input_x[idx]
        x = torch.from_numpy(x).float()
        # Y观测值处理
        y_col = self.input_y[idx]

        # 使用minmax
        if self.apply_log:
            x = (x - self.x_min) / (self.x_max - self.x_min)  # [0,1]
            x = (x * 2) - 1  # [-1,1]

            y_col = (y_col - self.y_min) / (self.y_max - self.y_min)  # [0,1]
            y_col = (y_col * 2) - 1  # [-1,1]

        # 处理观测值img condition
        concen_img_cond = y_col[:125].reshape(5,25).T
        hydra_img_cond = y_col[125:]

        img_cond_concen = np.zeros((5, 128, 128))
        img_cond_hydra = np.zeros((1, 128, 128))

        for idx in range(len(self.coordiante)):
            x_cor, y_cor = self.coordiante[idx]
            img_cond_concen[0, x_cor, y_cor] = concen_img_cond[idx, 0]
            img_cond_concen[1, x_cor, y_cor] = concen_img_cond[idx, 1]
            img_cond_concen[2, x_cor, y_cor] = concen_img_cond[idx, 2]
            img_cond_concen[3, x_cor, y_cor] = concen_img_cond[idx, 3]
            img_cond_concen[4, x_cor, y_cor] = concen_img_cond[idx, 4]
            img_cond_hydra[0, x_cor, y_cor] = hydra_img_cond[idx]


        # convert to tensors
        img_cond_concen = torch.from_numpy(img_cond_concen).float()
        img_cond_hydra = torch.from_numpy(img_cond_hydra).float()
        res_cond = torch.from_numpy(y_col).float()



        # return output tensors
        if self.recover_exp:
            original_x = self.source_x[idx]
            return x, (img_cond_concen, img_cond_hydra, res_cond), original_x
        else:
            return x, (img_cond_concen, img_cond_hydra, res_cond)

# Func: to create train,test dataloader
def dataloader_create(x_path, y_path, y_coordinates, batch_size=32, shuffle=True, num_workers=4, apply_log=True, recover_exp=True):
    """
    Args:
        apply_log: 是否应用lnK变换
        recover_exp: 是否返回原始K值（用于验证）
    """
    dataset = DiffusionDataset(x_path, y_path, y_coordinates, apply_log=apply_log, recover_exp=recover_exp)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return data_loader