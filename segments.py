"""
segment 提取与 rolling 解码。

约定：
    HZ          = 10
    DT_TOKEN    = 0.5 s  -> 每 5 帧成一个 token
    T_FUT       = 80 frames (8 s)
    K_TOKENS    = 16
    SEG_DIM     = 5 * 3 = 15  (5 frames × (dx, dy, dh))

每个 segment 是 "5 帧在该 segment 起点局部坐标系下的位移和朝向变化"。
起点定义为：上一个 segment 的最后一帧（rolling reference）；第 0 段起点为原点。
"""
from __future__ import annotations

import numpy as np

HZ        = 10
DT_TOKEN  = 0.5
STEP      = int(DT_TOKEN * HZ)   # 5
T_FUT     = 80
K_TOKENS  = T_FUT // STEP         # 16
SEG_DIM   = STEP * 3              # 15


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------
# 编码：trajectory -> segments
# ----------------------------------------------------------------------

def extract_segments(future_traj: np.ndarray) -> np.ndarray:
    """
    Args:
        future_traj: (T, 3) numpy，每帧 (x, y, heading)，世界系。
    Returns:
        (K, 15)，每个 segment 5 帧在该段起点局部系下的位移和角度差。
    """
    T = future_traj.shape[0]
    n = T // STEP
    if n == 0:
        return np.zeros((0, SEG_DIM), dtype=np.float32)

    traj = future_traj[: n * STEP].reshape(n, STEP, 3).astype(np.float32)

    # 每段的参考位姿：第 0 段为 (0,0,0)，第 k 段为第 k-1 段最末帧
    refs = np.zeros((n, 3), dtype=np.float32)
    if n > 1:
        refs[1:] = traj[:-1, -1, :]

    cos_h = np.cos(refs[:, 2:3])
    sin_h = np.sin(refs[:, 2:3])

    dx_g = traj[..., 0] - refs[:, 0:1]
    dy_g = traj[..., 1] - refs[:, 1:2]

    dx_l =  cos_h * dx_g + sin_h * dy_g
    dy_l = -sin_h * dx_g + cos_h * dy_g
    dh   = wrap_angle(traj[..., 2] - refs[:, 2:3])

    seg = np.stack([dx_l, dy_l, dh], axis=-1)   # (n, STEP, 3)
    return seg.reshape(n, SEG_DIM)


# ----------------------------------------------------------------------
# 解码：segments -> trajectory（rolling reference，逐段拼接）
# ----------------------------------------------------------------------

def decode_to_trajectory(segments: np.ndarray) -> np.ndarray:
    """
    Args:
        segments: (K, 15)
    Returns:
        (K*STEP, 3) 世界系轨迹。
        第 k 段的参考位姿 = 上一段（解码后的）最后一帧。
    """
    K = segments.shape[0]
    if K == 0:
        return np.zeros((0, 3), dtype=np.float32)
    seg = segments.reshape(K, STEP, 3).astype(np.float32)
    out = np.zeros((K * STEP, 3), dtype=np.float32)

    ref = np.zeros(3, dtype=np.float32)
    for k in range(K):
        cos_h, sin_h = np.cos(ref[2]), np.sin(ref[2])
        dx_l, dy_l, dh = seg[k, :, 0], seg[k, :, 1], seg[k, :, 2]
        x = ref[0] + cos_h * dx_l - sin_h * dy_l
        y = ref[1] + sin_h * dx_l + cos_h * dy_l
        h = wrap_angle(ref[2] + dh)
        out[k * STEP:(k + 1) * STEP, 0] = x
        out[k * STEP:(k + 1) * STEP, 1] = y
        out[k * STEP:(k + 1) * STEP, 2] = h
        ref = out[(k + 1) * STEP - 1]
    return out


def decode_to_trajectory_batch(segments: np.ndarray) -> np.ndarray:
    """
    Args:
        segments: (N, K, 15)
    Returns:
        (N, K*STEP, 3)
    """
    N, K, _ = segments.shape
    seg = segments.reshape(N, K, STEP, 3).astype(np.float32)
    out = np.zeros((N, K * STEP, 3), dtype=np.float32)
    ref = np.zeros((N, 3), dtype=np.float32)
    for k in range(K):
        cos_h = np.cos(ref[:, 2:3])
        sin_h = np.sin(ref[:, 2:3])
        dx_l = seg[:, k, :, 0]
        dy_l = seg[:, k, :, 1]
        dh   = seg[:, k, :, 2]
        x = ref[:, 0:1] + cos_h * dx_l - sin_h * dy_l
        y = ref[:, 1:2] + sin_h * dx_l + cos_h * dy_l
        h = wrap_angle(ref[:, 2:3] + dh)
        out[:, k * STEP:(k + 1) * STEP, 0] = x
        out[:, k * STEP:(k + 1) * STEP, 1] = y
        out[:, k * STEP:(k + 1) * STEP, 2] = h
        ref = out[:, (k + 1) * STEP - 1]
    return out


# ----------------------------------------------------------------------
# PyTorch 版本（可微，用于训练时的轨迹级 loss）
# ----------------------------------------------------------------------

def decode_to_trajectory_torch(segments):
    """
    Args:
        segments: (N, K, 15) torch tensor
    Returns:
        (N, K*STEP, 3) torch tensor，rolling decoded 全局轨迹。
    可微：每个 segment 经 cos/sin 旋转拼接，梯度可回传到 encoder/decoder。
    """
    import torch
    N, K, _ = segments.shape
    seg = segments.reshape(N, K, STEP, 3)
    xs, ys, hs = [], [], []
    ref_x = segments.new_zeros(N, 1)
    ref_y = segments.new_zeros(N, 1)
    ref_h = segments.new_zeros(N, 1)
    for k in range(K):
        cos_h = torch.cos(ref_h)
        sin_h = torch.sin(ref_h)
        dx_l = seg[:, k, :, 0]
        dy_l = seg[:, k, :, 1]
        dh   = seg[:, k, :, 2]
        x = ref_x + cos_h * dx_l - sin_h * dy_l
        y = ref_y + sin_h * dx_l + cos_h * dy_l
        h = ref_h + dh
        # heading wrap：用 atan2(sin, cos) 保持可微
        h = torch.atan2(torch.sin(h), torch.cos(h))
        xs.append(x); ys.append(y); hs.append(h)
        ref_x = x[:, -1:]
        ref_y = y[:, -1:]
        ref_h = h[:, -1:]
    X = torch.cat(xs, dim=1)
    Y = torch.cat(ys, dim=1)
    H = torch.cat(hs, dim=1)
    return torch.stack([X, Y, H], dim=-1)


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # 构造一条 8 秒匀速直行轨迹，验证 extract -> decode 是恒等映射
    t = np.arange(T_FUT) * 0.1
    traj = np.stack([10.0 * t, np.zeros_like(t), np.zeros_like(t)], axis=-1)
    segs = extract_segments(traj)
    rec  = decode_to_trajectory(segs)
    err  = np.max(np.abs(rec - traj))
    print(f"shape: traj={traj.shape}, segs={segs.shape}, rec={rec.shape}")
    print(f"max abs error (should be ~0): {err:.6e}")
    assert err < 1e-4, "extract/decode 不一致！"
    print("OK")
