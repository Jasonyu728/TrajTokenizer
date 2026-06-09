"""
从 nuPlan npz 文件构建 Task 1 数据集：
    输入 = ego_current_state (10,)
    标签 = ego_agent_future 经 vqvae_traj 编码后的 16 个 token

只跑一次，结果存成 cache 文件，后续训练/评测直接读 cache。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

# 让脚本能从根目录的 segments / models 导入
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tqdm import tqdm

from segments import K_TOKENS, T_FUT, extract_segments
from models import build_torch_tokenizer


def load_tokenizer(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = build_torch_tokenizer(
        a["quantizer"],
        in_dim=15, hidden=a["hidden"],
        num_codes=a.get("num_codes", 1024),
        emb_dim=a.get("emb_dim", 64),
        commit_beta=a.get("commit_beta", 0.25),
        levels=tuple(a.get("levels", (8, 8, 5, 5, 5))),
        num_codes_l1=a.get("num_codes_l1", 32),
        num_codes_l2=a.get("num_codes_l2", 256),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def extract_one(npz):
    """从一个 npz 文件提取 (state, future_traj) 对。"""
    if "ego_current_state" not in npz.files:
        return None
    if "ego_agent_future" not in npz.files:
        return None
    state = npz["ego_current_state"]
    fut = npz["ego_agent_future"]
    if state.shape != (10,) or fut.shape[0] < T_FUT or fut.shape[1] < 3:
        return None
    if not (np.isfinite(state).all() and np.isfinite(fut).all()):
        return None
    # 过滤几乎不动的轨迹
    span = np.linalg.norm(fut[-1, :2] - fut[0, :2])
    if span < 1.0:
        return None
    return state.astype(np.float32), fut[:T_FUT, :3].astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz_dir", required=True)
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--save", required=True)
    p.add_argument("--max_files", type=int, default=-1)
    p.add_argument("--batch_size", type=int, default=512,
                   help="tokenizer encode 的 batch 大小")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))
    if args.max_files > 0:
        files = files[:args.max_files]
    print(f"[scan] {len(files)} files in {args.npz_dir}")

    # ---- 1. 提取所有 (state, future_traj) ----
    states, futs = [], []
    for f in tqdm(files, desc="extract"):
        try:
            with np.load(f, allow_pickle=False) as d:
                item = extract_one(d)
        except Exception:
            continue
        if item is None:
            continue
        s, fut = item
        states.append(s)
        futs.append(fut)
    if not states:
        raise SystemExit("got 0 valid scenarios")
    states = np.stack(states, axis=0)              # (M, 10)
    futs = np.stack(futs, axis=0)                  # (M, 80, 3)
    print(f"[extract] {len(states)} scenarios")

    # ---- 2. trajectory -> segments (M, 16, 15) ----
    print("[segments] extracting...")
    segs_list = [extract_segments(fut) for fut in tqdm(futs, desc="seg")]
    segs = np.stack(segs_list, axis=0).astype(np.float32)   # (M, 16, 15)

    # ---- 3. segments -> tokens 用 vqvae ----
    print(f"[tokenize] loading tokenizer: {args.tokenizer_ckpt}")
    tok = load_tokenizer(args.tokenizer_ckpt, args.device)
    seg_flat = segs.reshape(-1, segs.shape[-1])    # (M*16, 15)
    print(f"[tokenize] encoding {len(seg_flat)} segments...")
    _, ids = tok.encode_decode(seg_flat, batch=args.batch_size * 16)
    tokens = ids.reshape(segs.shape[0], K_TOKENS).astype(np.int32)

    # ---- 4. 保存 ----
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path,
             states=states.astype(np.float32),
             tokens=tokens,
             vocab_size=np.int32(tok.num_codes))
    print(f"[save] {save_path}  "
          f"states={states.shape} tokens={tokens.shape} vocab={tok.num_codes}")
    print(f"[stats] token usage: {len(np.unique(tokens))}/{tok.num_codes} "
          f"({100 * len(np.unique(tokens)) / tok.num_codes:.1f}%)")


if __name__ == "__main__":
    main()
