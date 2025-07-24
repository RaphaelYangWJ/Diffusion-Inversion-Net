import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.io import loadmat


class DiffusionDataset(Dataset):
    def __init__(self, x_dir, y_dir, apply_log=True, recover_exp=False):
        """
        Args:
            x_path: input_x.npy路径 (128,128,800)
            y_path: input_y.npy路径 (150,800)
            apply_log: 是否对x数据应用对数变换
            recover_exp: 是否在最后一步恢复指数（用于输出）
        """
        self.input_x = np.load(x_dir)
        self.input_y = loadmat(y_dir)["conc_head_Ne"]

        # In(K)
        if apply_log:
            self.input_x = np.log(self.input_x)  # lnK变换
            self.x_min, self.x_max = self.input_x.min(), self.input_x.max()
        # change dimensions
        self.input_x = np.transpose(self.input_x, (2,0,1))
        self.input_x = self.input_x[:, np.newaxis, :, :]
        self.input_y = np.transpose(self.input_y, (1,0))

        # params
        self.apply_log = apply_log
        self.recover_exp = recover_exp

    def __len__(self):
        return self.input_x.shape[0]

    def __getitem__(self, idx):
        # d data processing
        x = self.input_x[idx]
        x = torch.from_numpy(x).float()
        # minmax
        if self.apply_log:
            x = (x - self.x_min) / (self.x_max - self.x_min)  # [0,1]
            x = (x * 2) - 1                                  # [-1,1]

        # y data processing
        y_col = self.input_y[idx]
        y_concentration = y_col[:125].reshape(25, 5)
        y_hydraulic_head = y_col[125:]
        # convert to tensors
        y_concentration = torch.from_numpy(y_concentration).float()
        y_hydraulic_head = torch.from_numpy(y_hydraulic_head).float()

        if self.recover_exp:
            original_x = torch.from_numpy(self.input_x[:,:,idx]).float().unsqueeze(0)
            return x, (y_concentration, y_hydraulic_head), original_x
        else:
            return x, (y_concentration, y_hydraulic_head)

# Func: to create train,test dataloader
def dataloader_create(x_path, y_path, batch_size=32, shuffle=True, num_workers=4, apply_log=True, recover_exp=True):
    """
    Args:
        apply_log: 是否应用lnK变换
        recover_exp: 是否返回原始K值（用于验证）
    """
    dataset = DiffusionDataset(x_path, y_path, apply_log=apply_log, recover_exp=recover_exp)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return data_loader