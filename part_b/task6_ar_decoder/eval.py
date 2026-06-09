"""
Evaluate Task6 autoregressive token decoder.

Reports both teacher-forced token metrics and true autoregressive decode
metrics. The latter is the one that matters for downstream simulation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from part_b.task4_dp_encoder.model import EncoderConfig
from part_b.task4_dp_encoder.train import FullSceneDataset, load_token_segments
from part_b.task6_ar_decoder.model import DPARTokenModel
from segments import K_TOKENS, decode_to_trajectory_batch


def load_cache(path: str):
    d = np.load(path)
    return {
        "states": d["states"].astype(np.float32),
        "nbrs": d["nbrs"].astype(np.float32),
        "static": d["static"].astype(np.float32),
        "lanes": d["lanes"].astype(np.float32),
        "lsl": d["lanes_speed_limit"].astype(np.float32),
        "lhsl": d["lanes_has_speed_limit"].astype(np.bool_),
        "route": d["route"].astype(np.float32),
        "route_valid": d["route_valid"].astype(np.float32),
        "tokens": d["tokens"].astype(np.int64),
        "vocab_size": int(d["vocab_size"]),
    }


def load_forecaster(ckpt_path: str, device: str, ref_cache: dict,
                    token_segments=None):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    cfg = EncoderConfig(
        hidden_dim=a["hidden_dim"],
        agent_num=ref_cache["nbrs"].shape[1],
        static_objects_num=ref_cache["static"].shape[1],
        static_objects_state_dim=ref_cache["static"].shape[-1],
        lane_num=ref_cache["lanes"].shape[1],
        lane_len=ref_cache["lanes"].shape[2],
        time_len=ref_cache["nbrs"].shape[2],
        encoder_drop_path_rate=a["dropout"],
        encoder_depth=a["encoder_depth"],
        num_heads=a["num_heads"],
        device=device,
    )
    model = DPARTokenModel(
        cfg=cfg,
        state_dim=ref_cache["states"].shape[1],
        lane_f=ref_cache["lanes"].shape[-1],
        k_tokens=ref_cache["tokens"].shape[1],
        vocab_size=ckpt["vocab_size"],
        num_attn_layers=a["num_attn_layers"],
        decoder_layers=a["decoder_layers"],
        dropout=a["dropout"],
        decoder_type=a.get("decoder_type", "transformer"),
        use_segment_embedding=a.get("use_segment_embedding", False),
        use_roll_state=a.get("use_roll_state", False),
        smart_context_every_step=a.get("smart_context_every_step", False),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    if (
        a.get("decoder_type", "transformer") == "smart_gru"
        or a.get("use_segment_embedding", False)
        or a.get("use_roll_state", False)
    ):
        if token_segments is None:
            raise ValueError("checkpoint requires token_segments; pass tokenizer_ckpt")
        model.set_token_segments(token_segments)
    model.eval()
    return model


def token_metrics(pred: np.ndarray, gt: np.ndarray):
    return {
        "token_acc_top1": float((pred == gt).mean()),
        "token_acc_per_position": (pred == gt).mean(axis=0).tolist(),
    }


def decode_token_trajs(tokens: np.ndarray, token_segments: torch.Tensor):
    if tokens.shape[1] != K_TOKENS:
        raise ValueError(f"expected {K_TOKENS} tokens, got {tokens.shape[1]}")

    with torch.no_grad():
        ids = torch.from_numpy(tokens.reshape(-1)).long().to(token_segments.device)
        seg = token_segments[ids].cpu().numpy()
    seg = seg.reshape(tokens.shape[0], K_TOKENS, -1)
    return decode_to_trajectory_batch(seg)


def decode_metrics(pred: np.ndarray, gt: np.ndarray, token_segments: torch.Tensor):
    pred_traj = decode_token_trajs(pred, token_segments)
    gt_traj = decode_token_trajs(gt, token_segments)
    dist = np.linalg.norm(pred_traj[..., :2] - gt_traj[..., :2], axis=-1)
    return {
        "ade_m": float(dist.mean()),
        "fde_m": float(dist[:, -1].mean()),
    }


def oracle_decode_metrics(candidates: np.ndarray, gt: np.ndarray,
                          token_segments: torch.Tensor):
    N, B, K = candidates.shape
    flat = candidates.reshape(N * B, K)
    pred_traj = decode_token_trajs(flat, token_segments).reshape(N, B, -1, 3)
    gt_traj = decode_token_trajs(gt, token_segments)
    dist = np.linalg.norm(
        pred_traj[..., :2] - gt_traj[:, None, :, :2],
        axis=-1,
    )
    ade = dist.mean(axis=-1)
    fde = dist[..., -1]
    best_ade_idx = ade.argmin(axis=1)
    best_fde_idx = fde.argmin(axis=1)
    row = np.arange(N)
    best_ade_tokens = candidates[row, best_ade_idx]
    return {
        "oracle_beam_size": int(B),
        "oracle_ade_m": float(ade[row, best_ade_idx].mean()),
        "oracle_fde_at_best_ade_m": float(fde[row, best_ade_idx].mean()),
        "oracle_fde_m": float(fde[row, best_fde_idx].mean()),
        "oracle_token_acc_top1_at_best_ade": float((best_ade_tokens == gt).mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer_ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--beam_size", type=int, default=1)
    p.add_argument("--oracle_beam_size", type=int, default=0,
                   help="If >1, save oracle ADE/FDE over this many beam candidates.")
    p.add_argument("--skip_teacher_forcing", action="store_true",
                   help="Skip teacher-forced metrics to speed up AR/beam eval.")
    p.add_argument("--amp", action="store_true",
                   help="Use CUDA autocast during model forward/decode.")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cache = load_cache(args.cache)
    M = len(cache["states"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(M)
    n_val = int(M * args.val_ratio)
    val_idx = perm[:n_val]
    print(f"[val] {n_val} scenarios")
    print(f"[decode] mode={'beam' if args.beam_size > 1 else 'greedy'} beam_size={args.beam_size}")

    ds = FullSceneDataset(
        val_idx,
        cache["states"], cache["nbrs"], cache["static"], cache["lanes"],
        cache["lsl"], cache["lhsl"], cache["route"], cache["route_valid"],
        cache["tokens"],
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    token_segments = load_token_segments(args.tokenizer_ckpt, args.device)
    model = load_forecaster(args.ckpt, args.device, cache, token_segments)

    all_tf_pred, all_ar_pred, all_gt = [], [], []
    all_oracle_candidates = []
    use_amp = args.amp and str(args.device).startswith("cuda")
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}
            target = batch.pop("tokens")

            with torch.cuda.amp.autocast(enabled=use_amp):
                tf_pred = None
                if not args.skip_teacher_forcing:
                    tf_logits = model(batch, target_tokens=target)
                    tf_pred = tf_logits.argmax(-1)
                if args.oracle_beam_size > 1:
                    candidates, _ = model.beam_search_decode_candidates(
                        batch, beam_size=args.oracle_beam_size)
                    all_oracle_candidates.append(candidates.cpu().numpy())
                    if args.beam_size == args.oracle_beam_size:
                        ar_pred = candidates[:, 0]
                    elif args.beam_size > 1:
                        ar_pred = model.beam_search_decode(batch, beam_size=args.beam_size)
                    else:
                        ar_pred = model.greedy_decode(batch)
                elif args.beam_size > 1:
                    ar_pred = model.beam_search_decode(batch, beam_size=args.beam_size)
                else:
                    ar_pred = model.greedy_decode(batch)

            if tf_pred is not None:
                all_tf_pred.append(tf_pred.cpu().numpy())
            all_ar_pred.append(ar_pred.cpu().numpy())
            all_gt.append(target.cpu().numpy())

    ar_pred = np.concatenate(all_ar_pred, axis=0)
    gt = np.concatenate(all_gt, axis=0)

    tf_tok = None
    if all_tf_pred:
        tf_pred = np.concatenate(all_tf_pred, axis=0)
        tf_tok = token_metrics(tf_pred, gt)
    ar_tok = token_metrics(ar_pred, gt)
    ar_traj = decode_metrics(ar_pred, gt, token_segments)
    oracle = None
    if all_oracle_candidates:
        oracle_candidates = np.concatenate(all_oracle_candidates, axis=0)
        oracle = oracle_decode_metrics(oracle_candidates, gt, token_segments)

    if tf_tok is not None:
        print("\n[teacher-forcing token accuracy]")
        print(f"  top-1 = {tf_tok['token_acc_top1']:.4f}")
        print("  per-position top-1:",
              [round(x, 3) for x in tf_tok["token_acc_per_position"]])

    print("\n[autoregressive token accuracy]")
    print(f"  top-1 = {ar_tok['token_acc_top1']:.4f}")
    print("  per-position top-1:",
          [round(x, 3) for x in ar_tok["token_acc_per_position"]])
    print(f"\n  ADE = {ar_traj['ade_m']:.4f} m")
    print(f"  FDE = {ar_traj['fde_m']:.4f} m")
    if oracle is not None:
        print("\n[beam oracle]")
        print(f"  beam = {oracle['oracle_beam_size']}")
        print(f"  oracle ADE = {oracle['oracle_ade_m']:.4f} m")
        print(f"  oracle FDE@bestADE = {oracle['oracle_fde_at_best_ade_m']:.4f} m")
        print(f"  oracle FDE = {oracle['oracle_fde_m']:.4f} m")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "n_val": int(n_val),
        "vocab_size": int(cache["vocab_size"]),
        "decode_mode": "beam" if args.beam_size > 1 else "greedy",
        "beam_size": int(args.beam_size),
        "autoregressive": {
            **ar_tok,
            **ar_traj,
        },
    }
    if tf_tok is not None:
        result["teacher_forcing"] = tf_tok
    if oracle is not None:
        result["beam_oracle"] = oracle
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[save] {out_path}")


if __name__ == "__main__":
    main()
