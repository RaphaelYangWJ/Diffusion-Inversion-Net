import h5py
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


# Class: Dataset
class DiffusionDataset(Dataset):
    def __init__(self, data_dir, obs_pos_dir, norm_params=None, is_hard_data=False, train_size=5000):
        """
        Args:
            data_dir: h5 存储路径
            obs_pos_dir: 观测值坐标信息路径
            norm_params: testset使用
            hard_data: 是否在原图中对观测值坐标进行采样
        """
        # 变量读取
        with h5py.File(data_dir, 'r') as f:
            self.target = f['target'][:train_size]
            self.conc_channel = f['conc_channel'][:train_size]
            self.head_channel = f['head_channel'][:train_size]
            self.conc_res = f['conc_res'][:train_size]
            self.head_res = f['head_res'][:train_size]


        # 观测值坐标列表 生成掩码矩阵
        obs_pos = open(obs_pos_dir, "r").read().split("\n")
        coordiante = []
        for i in obs_pos:
            coordiante.append([int(i.split("\t")[0]), int(i.split("\t")[1])])
        self.obs_mask = np.zeros((self.target.shape[1], self.target.shape[2]), dtype=np.int32)
        self.obs_mask_nan = np.full((self.target.shape[1], self.target.shape[2]), np.nan)
        for x, y in coordiante:
            self.obs_mask[x, y] = 1  # 注意：y是行号，x是列号
            self.obs_mask_nan[x, y] = 1
        self.obs_mask_nan = self.obs_mask_nan[np.newaxis, np.newaxis, :, :]

        # 维度变换
        self.obs_mask = np.tile(self.obs_mask[np.newaxis, np.newaxis, :, :], (self.target.shape[0], 1, 1, 1))
        self.target = self.target[:, np.newaxis, :, :]

        # 掩码没有观测值的channel_dx = nan
        self.conc_channel = self.conc_channel * self.obs_mask_nan
        self.head_channel = self.head_channel * self.obs_mask_nan

        # 提前获取channel_dx的极值
        self.conc_channel_min, self.conc_channel_max = np.nanmin(self.conc_channel), np.nanmax(self.conc_channel)
        self.head_channel_min, self.head_channel_max = np.nanmin(self.head_channel), np.nanmax(self.head_channel)


        # 转换为Tensor
        self.target = self._to_tensor(self.target)
        self.conc_channel = self._to_tensor(self.conc_channel)
        self.head_channel = self._to_tensor(self.head_channel)
        self.conc_res = self._to_tensor(self.conc_res)
        self.head_res = self._to_tensor(self.head_res)
        self.obs_mask = self._to_tensor(self.obs_mask)



        # 归一化参数加载
        if norm_params is not None:
            self.target_min, self.target_max = norm_params["target_min"], norm_params["target_max"]
            self.conc_channel_min, self.conc_channel_max = norm_params["conc_channel_min"], norm_params[
                "conc_channel_max"]
            self.head_channel_min, self.head_channel_max = norm_params["head_channel_min"], norm_params[
                "head_channel_max"]
            self.conc_res_min, self.conc_res_max = norm_params["conc_res_min"], norm_params["conc_res_max"]
            self.head_res_min, self.head_res_max = norm_params["head_res_min"], norm_params["head_res_max"]
        else:
            self.target_min, self.target_max = self.target.min(), self.target.max()
            # self.conc_channel_min, self.conc_channel_max = self.conc_channel.min(), self.conc_channel.max()
            # self.head_channel_min, self.head_channel_max = self.head_channel.min(), self.head_channel.max()
            self.conc_res_min, self.conc_res_max = self.conc_res.min(), self.conc_res.max()
            self.head_res_min, self.head_res_max = self.head_res.min(), self.head_res.max()

        # 归一化
        self.target = self._minmax_norm(self.target, self.target_min, self.target_max)
        self.conc_channel = self._minmax_norm(self.conc_channel, self.conc_channel_min, self.conc_channel_max)
        self.head_channel = self._minmax_norm(self.head_channel, self.head_channel_min, self.head_channel_max)
        self.conc_res = self._minmax_norm(self.conc_res, self.conc_res_min, self.conc_res_max)
        self.head_res = self._minmax_norm(self.head_res, self.head_res_min, self.head_res_max)

        self.hard_data = self.target * self.obs_mask

        # Channel Condition, Res Condition各自拼接
        self.channel_dx = torch.cat([self.conc_channel, self.head_channel], dim=1)
        self.channel_dx = torch.nan_to_num(self.channel_dx, nan=0.0)

        self.res_dx = torch.cat([self.conc_res, self.head_res], dim=1)
        if is_hard_data == True:
            self.channel_dx = torch.cat([self.channel_dx, self.hard_data], dim=1)

    def _minmax_norm(self, x, xmin, xmax):
        """Min-Max 到 [-1, 1]"""
        return 2 * (x - xmin) / (xmax - xmin) - 1

    def _inverse_minmax(self, x, xmin, xmax):
        """反归一化到原物理值"""
        return (x + 1) / 2 * (xmax - xmin) + xmin

    def _to_tensor(self, arr):
        """numpy → torch.float32"""
        if isinstance(arr, np.ndarray):
            arr = torch.tensor(arr, dtype=torch.float32)
        return arr

    def get_norm_params(self):
        """返回当前归一化参数"""
        return {
            "target_min": self.target_min.item(),
            "target_max": self.target_max.item(),
            "conc_channel_min": self.conc_channel_min.item(),
            "conc_channel_max": self.conc_channel_max.item(),
            "head_channel_min": self.head_channel_min.item(),
            "head_channel_max": self.head_channel_max.item(),
            "conc_res_min": self.conc_res_min.item(),
            "conc_res_max": self.conc_res_max.item(),
            "head_res_min": self.head_res_min.item(),
            "head_res_max": self.head_res_max.item(),
        }

    def get_size_params(self):
        return {
            "channel_size": self.target.shape[1],
            "img_size": self.target.shape[2],
            "res_dx_size": self.res_dx.shape[1],
            "channel_dx_size": self.channel_dx.shape[1],
        }

    def __len__(self):
        return self.target.shape[0]

    def __getitem__(self, idx):

        # 返回数据
        return {
            "target": self.target[idx],
            "channel_dx": self.channel_dx[idx],
            "res_dx": self.res_dx[idx],
            "mask_matrix": self.obs_mask[idx],
            "hard_data": self.hard_data[idx],
        }


# Func: Dataloader
def dataloader(data_dir,
               obs_pos_dir,
               set_type,
               batch_size=32,
               shuffle=True,
               num_workers=4,
               norm_params=None,
               is_hard_data=False,
               train_size=5000):
    """
    Args:
        data_dir: 数据集路径
        set_type: 测试集或验证集
        batch_size: 默认32
        shuffle: 默认为True
        num_workers: 默认为4，并行数量
        norm_params: 测试集需要填写，使用验证集返回的params
    """

    if set_type == "train":
        dataset = DiffusionDataset(data_dir, obs_pos_dir, norm_params=None, is_hard_data=is_hard_data,
                                   train_size=train_size)
        norm_params_train = dataset.get_norm_params()
        model_params = dataset.get_size_params()
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
        return data_loader, norm_params_train, model_params
    else:  # testset
        dataset = DiffusionDataset(data_dir, obs_pos_dir, norm_params=norm_params, is_hard_data=is_hard_data,
                                   train_size=train_size)
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return data_loader