"""
三种 tokenizer：
    - KMeansTokenizer      （baseline）
    - VQVAETokenizer       （MLP encoder/decoder + EMA codebook）
    - FSQTokenizer         （MLP encoder + finite scalar quantization）

所有方法都暴露一致接口：
    encode_decode(x_np)  ->  (x_hat_np, idx_np)        # numpy in, numpy out
    num_codes                                            # 总码字数

对于神经网络方法（VQVAE / FSQ），训练用 forward(x)。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# K-means baseline
# ======================================================================

class KMeansTokenizer:
    """sklearn KMeans 拟合的码本，最近邻 lookup。"""

    def __init__(self, centroids: np.ndarray):
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.num_codes = int(self.centroids.shape[0])

    @classmethod
    def fit(cls, segs: np.ndarray, num_codes: int = 1024,
            max_samples: int = 200_000, seed: int = 0) -> "KMeansTokenizer":
        from sklearn.cluster import KMeans
        x = segs.reshape(-1, segs.shape[-1]).astype(np.float32)
        if len(x) > max_samples:
            rng = np.random.default_rng(seed)
            x = x[rng.choice(len(x), max_samples, replace=False)]
        km = KMeans(n_clusters=num_codes, n_init=4, random_state=seed,
                    verbose=0).fit(x)
        return cls(km.cluster_centers_.astype(np.float32))

    def save(self, path: str):
        np.savez(path, centroids=self.centroids)

    @classmethod
    def load(cls, path: str) -> "KMeansTokenizer":
        d = np.load(path)
        return cls(d["centroids"])

    def encode_decode(self, x: np.ndarray,
                      batch: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
        """
        x: (M, D) numpy
        return: (recon (M, D), idx (M,))
        """
        recons, idxs = [], []
        c = self.centroids                       # (K, D)
        c_sq = (c ** 2).sum(-1)                  # (K,)
        for i in range(0, len(x), batch):
            b = x[i:i + batch]
            d = (b ** 2).sum(-1, keepdims=True) - 2 * b @ c.T + c_sq[None]
            idx = d.argmin(-1)
            idxs.append(idx)
            recons.append(c[idx])
        return np.concatenate(recons), np.concatenate(idxs)


# ======================================================================
# VQ-VAE
# ======================================================================

class EMAVectorQuantizer(nn.Module):
    """
    Vector quantizer with EMA codebook update (van den Oord 2017 的标准做法)。
    比纯梯度更新更稳定，不容易坍缩。
    """

    def __init__(self, num_codes: int, emb_dim: int,
                 commit_beta: float = 0.25,
                 decay: float = 0.99, eps: float = 1e-5):
        super().__init__()
        self.num_codes = num_codes
        self.emb_dim = emb_dim
        self.beta = commit_beta
        self.decay = decay
        self.eps = eps

        codebook = torch.randn(num_codes, emb_dim) * 0.05
        self.register_buffer("codebook", codebook)
        self.register_buffer("ema_cluster_size", torch.zeros(num_codes))
        self.register_buffer("ema_codebook_sum", codebook.clone())
        self.register_buffer("initialized", torch.zeros(1))   # 标记是否用 batch 初始化过

    def forward(self, z: torch.Tensor):
        """
        z: (B, D) 连续 embedding
        return: z_q (B, D, straight-through), idx (B,), commit_loss
        """
        # 第一次 forward 时，如果码本还是随机的，用当前 batch 初始化（防止饿死）
        if self.training and not self._init_done():
            self._init_from_batch(z)

        # 距离 ‖z - c‖²
        z_sq = (z ** 2).sum(-1, keepdim=True)
        c_sq = (self.codebook ** 2).sum(-1)
        d = z_sq - 2 * z @ self.codebook.t() + c_sq[None]
        idx = d.argmin(-1)                                 # (B,)
        z_q = self.codebook[idx]                           # (B, D)

        # EMA 更新（只在训练时）+ 死码字复活
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(idx, self.num_codes).float()   # (B, K)
                cluster_size = one_hot.sum(0)                       # (K,)
                codebook_sum = one_hot.t() @ z                      # (K, D)

                self.ema_cluster_size.mul_(self.decay).add_(
                    cluster_size, alpha=1 - self.decay)
                self.ema_codebook_sum.mul_(self.decay).add_(
                    codebook_sum, alpha=1 - self.decay)

                n = self.ema_cluster_size.sum()
                stabilized = ((self.ema_cluster_size + self.eps) /
                              (n + self.num_codes * self.eps)) * n
                self.codebook.copy_(
                    self.ema_codebook_sum / stabilized.unsqueeze(-1))

                # 死码字复活：用当前 batch 的随机样本替换长期未用的码字
                self._revive_dead_codes(z)

        commit_loss = self.beta * F.mse_loss(z_q.detach(), z)
        z_q_st = z + (z_q - z).detach()
        return z_q_st, idx, commit_loss

    def _init_done(self) -> bool:
        return bool(self.initialized.item())

    @torch.no_grad()
    def _init_from_batch(self, z: torch.Tensor):
        """用第一个 batch 的 encoder 输出初始化码本（K-means++ 思想的简化版）。"""
        B = z.shape[0]
        if B >= self.num_codes:
            idx = torch.randperm(B, device=z.device)[:self.num_codes]
            init = z[idx]
        else:
            # batch 小于码本时，循环采样
            reps = self.num_codes // B + 1
            init = z.repeat(reps, 1)[:self.num_codes]
            init = init + torch.randn_like(init) * 0.01
        self.codebook.copy_(init)
        self.ema_codebook_sum.copy_(init)
        self.ema_cluster_size.fill_(1.0)
        self.initialized.fill_(1)

    @torch.no_grad()
    def _revive_dead_codes(self, z: torch.Tensor,
                           usage_thresh: float = 1.0):
        """EMA 使用次数低于 thresh 的码字，用 batch 里随机样本替换。"""
        dead = self.ema_cluster_size < usage_thresh        # (K,)
        n_dead = int(dead.sum().item())
        if n_dead == 0:
            return
        B = z.shape[0]
        sample_idx = torch.randint(0, B, (n_dead,), device=z.device)
        replacement = z[sample_idx] + torch.randn_like(z[sample_idx]) * 0.01
        self.codebook[dead] = replacement
        self.ema_codebook_sum[dead] = replacement
        self.ema_cluster_size[dead] = 1.0


class VQVAETokenizer(nn.Module):
    def __init__(self, in_dim: int = 15, hidden: int = 128,
                 num_codes: int = 1024, emb_dim: int = 64,
                 commit_beta: float = 0.25):
        super().__init__()
        # 输入归一化：buffer，先用 fit_input_stats 填充
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, emb_dim),
            # BatchNorm 比 LayerNorm 更适合此处：强制每一维跨 batch 的方差≈1，
            # 这样 FSQ/VQ 量化空间才能被均匀填满。affine=False 避免模型再把方差拉回去。
            nn.BatchNorm1d(emb_dim, affine=False),
        )
        self.quantizer = EMAVectorQuantizer(num_codes, emb_dim, commit_beta)
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, in_dim),
        )
        self.num_codes = num_codes
        self.in_dim = in_dim
        self.emb_dim = emb_dim

    @torch.no_grad()
    def fit_input_stats(self, x: torch.Tensor):
        """用一批数据估计输入 mean/std，写入 buffer。训练前调用一次。"""
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(x.std(0).clamp_min(1e-5))

    def forward(self, x):
        x_n = (x - self.in_mean) / self.in_std        # 归一化
        z = self.encoder(x_n)
        z_q, idx, q_loss = self.quantizer(z)
        x_hat_n = self.decoder(z_q)
        x_hat = x_hat_n * self.in_std + self.in_mean   # 反归一化
        return x_hat, idx, q_loss

    @torch.no_grad()
    def encode_decode(self, x_np: np.ndarray,
                      batch: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
        device = next(self.parameters()).device
        recons, idxs = [], []
        self.eval()
        for i in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[i:i + batch]).float().to(device)
            x_hat, idx, _ = self.forward(x)
            recons.append(x_hat.cpu().numpy())
            idxs.append(idx.cpu().numpy())
        return np.concatenate(recons), np.concatenate(idxs)


# ======================================================================
# Hierarchical Residual VQ (HR-VQ)
#   两级码本：L1 编码"粗意图"，L2 编码"细节修正"。
#   总有效组合数 = num_codes_l1 × num_codes_l2，远大于单层 VQ-VAE。
# ======================================================================

class HierarchicalRVQ(nn.Module):
    """两级残差 VQ：z -> q1(z) + q2(z - q1(z))。"""

    def __init__(self, num_codes_l1: int, num_codes_l2: int,
                 emb_dim: int, commit_beta: float = 0.25,
                 decay: float = 0.99):
        super().__init__()
        self.q1 = EMAVectorQuantizer(num_codes_l1, emb_dim, commit_beta, decay)
        self.q2 = EMAVectorQuantizer(num_codes_l2, emb_dim, commit_beta, decay)
        self.num_codes_l1 = num_codes_l1
        self.num_codes_l2 = num_codes_l2
        # 用于把 (idx1, idx2) 合成单个整数 token id：方便后续统计 / 可视化
        self.num_codes = num_codes_l1 * num_codes_l2

    def forward(self, z: torch.Tensor):
        # 第一级：直接量化 z
        z_q1, idx1, loss1 = self.q1(z)
        # 第二级：量化残差
        residual = z - z_q1
        z_q2, idx2, loss2 = self.q2(residual)
        z_q = z_q1 + z_q2
        loss = loss1 + loss2
        # 合并 idx：用于诊断（不参与梯度）
        idx = idx1 * self.num_codes_l2 + idx2
        return z_q, idx, loss


class HRVQTokenizer(nn.Module):
    def __init__(self, in_dim: int = 15, hidden: int = 128,
                 num_codes_l1: int = 32, num_codes_l2: int = 256,
                 emb_dim: int = 64, commit_beta: float = 0.25):
        super().__init__()
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, emb_dim),
            nn.BatchNorm1d(emb_dim, affine=False),
        )
        self.quantizer = HierarchicalRVQ(num_codes_l1, num_codes_l2,
                                         emb_dim, commit_beta)
        self.decoder = nn.Sequential(
            nn.Linear(emb_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, in_dim),
        )
        self.num_codes = self.quantizer.num_codes
        self.in_dim = in_dim
        self.emb_dim = emb_dim

    @torch.no_grad()
    def fit_input_stats(self, x: torch.Tensor):
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(x.std(0).clamp_min(1e-5))

    def forward(self, x):
        x_n = (x - self.in_mean) / self.in_std
        z = self.encoder(x_n)
        z_q, idx, q_loss = self.quantizer(z)
        x_hat_n = self.decoder(z_q)
        x_hat = x_hat_n * self.in_std + self.in_mean
        return x_hat, idx, q_loss

    @torch.no_grad()
    def encode_decode(self, x_np: np.ndarray,
                      batch: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
        device = next(self.parameters()).device
        recons, idxs = [], []
        self.eval()
        for i in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[i:i + batch]).float().to(device)
            x_hat, idx, _ = self.forward(x)
            recons.append(x_hat.cpu().numpy())
            idxs.append(idx.cpu().numpy())
        return np.concatenate(recons), np.concatenate(idxs)


# ======================================================================
# FSQ (Finite Scalar Quantization)
#   Mentzer et al. 2023, "Finite Scalar Quantization: VQ-VAE Made Simple"
#
# 核心：encoder 输出 D 维向量 -> tanh 压到 [-1,1] -> 按每维 L 个等级 round
#   D=5, levels=(8,8,5,5,5) -> 8·8·5·5·5 = 1000 codes
# 优点：没有显式 codebook，无坍缩问题，code 分布天然均匀。
# ======================================================================

class FSQ(nn.Module):
    def __init__(self, levels=(8, 8, 5, 5, 5)):
        super().__init__()
        L = torch.tensor(levels, dtype=torch.float32)
        self.register_buffer("levels", L)
        # 索引基底：(1, L0, L0*L1, ...)，把多维整数编码成单个 int
        basis = torch.cumprod(
            torch.cat([torch.tensor([1.0]), L[:-1]]), dim=0)
        self.register_buffer("basis", basis)
        self.dim = len(levels)
        self.num_codes = int(np.prod(levels))

    def forward(self, z: torch.Tensor):
        """
        z: (B, D)，D = len(levels)
        return: z_q (B, D, straight-through), idx (B,), zero-loss tensor
        """
        half = (self.levels - 1) / 2                    # 每维量化范围 ±half
        bounded = torch.tanh(z) * half
        z_q = bounded + (torch.round(bounded) - bounded).detach()  # STE

        # 整数索引（兼容老版 PyTorch：clamp 不接受 (int, Tensor)，改用 minimum）
        upper = self.levels.long() - 1                                # (D,)
        per_dim = (z_q.detach() + half).round().long().clamp_min(0)   # (B, D)
        per_dim = torch.minimum(per_dim, upper)                       # 广播 (B,D) vs (D,)
        idx = (per_dim.float() * self.basis).sum(-1).long()           # (B,)

        zero = torch.zeros((), device=z.device)
        return z_q, idx, zero


class FSQTokenizer(nn.Module):
    def __init__(self, in_dim: int = 15, hidden: int = 128,
                 levels=(8, 8, 5, 5, 5)):
        super().__init__()
        self.fsq = FSQ(levels)
        D = self.fsq.dim
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, D),
            nn.BatchNorm1d(D, affine=False),   # 强制每一维跨 batch std≈1，覆盖 FSQ 整个网格
        )
        self.decoder = nn.Sequential(
            nn.Linear(D, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, in_dim),
        )
        self.num_codes = self.fsq.num_codes
        self.in_dim = in_dim
        self.levels = tuple(levels)

    @torch.no_grad()
    def fit_input_stats(self, x: torch.Tensor):
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(x.std(0).clamp_min(1e-5))

    def forward(self, x):
        x_n = (x - self.in_mean) / self.in_std
        z = self.encoder(x_n)
        z_q, idx, q_loss = self.fsq(z)
        x_hat_n = self.decoder(z_q)
        x_hat = x_hat_n * self.in_std + self.in_mean
        return x_hat, idx, q_loss

    @torch.no_grad()
    def encode_decode(self, x_np: np.ndarray,
                      batch: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
        device = next(self.parameters()).device
        recons, idxs = [], []
        self.eval()
        for i in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[i:i + batch]).float().to(device)
            x_hat, idx, _ = self.forward(x)
            recons.append(x_hat.cpu().numpy())
            idxs.append(idx.cpu().numpy())
        return np.concatenate(recons), np.concatenate(idxs)


# ======================================================================
# 工厂函数：根据 args / ckpt 还原模型
# ======================================================================

def build_torch_tokenizer(quantizer: str, **kw) -> nn.Module:
    if quantizer == "vqvae":
        return VQVAETokenizer(
            in_dim=kw.get("in_dim", 15),
            hidden=kw.get("hidden", 128),
            num_codes=kw.get("num_codes", 1024),
            emb_dim=kw.get("emb_dim", 64),
            commit_beta=kw.get("commit_beta", 0.25),
        )
    if quantizer == "fsq":
        return FSQTokenizer(
            in_dim=kw.get("in_dim", 15),
            hidden=kw.get("hidden", 128),
            levels=tuple(kw.get("levels", (8, 8, 5, 5, 5))),
        )
    if quantizer == "rvq":
        return HRVQTokenizer(
            in_dim=kw.get("in_dim", 15),
            hidden=kw.get("hidden", 128),
            num_codes_l1=kw.get("num_codes_l1", 32),
            num_codes_l2=kw.get("num_codes_l2", 256),
            emb_dim=kw.get("emb_dim", 64),
            commit_beta=kw.get("commit_beta", 0.25),
        )
    raise ValueError(f"unknown quantizer: {quantizer}")
