"""
TokenPlanner：nuPlan AbstractPlanner 的子类。
每个 sim 时刻调用 compute_planner_trajectory(input)，返回一条 8 秒未来轨迹。

数据流：
    nuPlan PlannerInput
       ↓  DP 的 DataProcessor.observation_adapter
    inputs dict（字段名跟 npz 一致）
       ↓  Task 4 model.forward
    logits (1, 16, vocab)
       ↓  argmax + Part A tokenizer 解码
    (16, 5, 3) segments  →  rolling decode  →  (80, 3) trajectory
       ↓  转 nuPlan InterpolatedTrajectory
    返回给 nuPlan sim
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Dict, Type

warnings.filterwarnings("ignore")

import numpy as np
import torch

# ----------------------------------------------------------------------
# Path setup：通过环境变量配置 DP 项目和 TrajTokenizer 的位置
# ----------------------------------------------------------------------
_DP_ROOT = os.environ.get("DP_ROOT", "")
_TT_ROOT = os.environ.get(
    "TT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
for p in (_DP_ROOT, _TT_ROOT):
    if p and p not in sys.path:
        sys.path.insert(0, p)

# ----------------------------------------------------------------------
# nuPlan
# ----------------------------------------------------------------------
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.observation.observation_type import Observation, DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import transform_predictions_to_states
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner, PlannerInitialization, PlannerInput,
)

# ----------------------------------------------------------------------
# DP 项目里复用的部分（数据处理 + 配置）
# ----------------------------------------------------------------------
from diffusion_planner.data_process.data_processor import DataProcessor
from diffusion_planner.utils.config import Config

# ----------------------------------------------------------------------
# 我们自己的模型和 tokenizer
# ----------------------------------------------------------------------
from part_b.task4_dp_encoder.model import DPTokenHeadModel, EncoderConfig
from models import build_torch_tokenizer
from segments import decode_to_trajectory, decode_to_trajectory_batch


def _identity_guidance(ego_state, predictions):
    """Diffusion guidance 占位函数。我们不用 diffusion，所以是 no-op。"""
    return predictions


class TokenPlanner(AbstractPlanner):

    def __init__(
        self,
        args_file: str,
        predictor_ckpt: str,
        tokenizer_ckpt: str,
        past_trajectory_sampling: TrajectorySampling,
        future_trajectory_sampling: TrajectorySampling,
        device: str = "cuda",
        # ── progress rerank 参数 ──
        rerank_k: int = 5,           # top-k 候选
        rerank_first_n: int = 4,     # 前 N 个 token 做 rerank（约 2s 执行段）
        rerank_progress_weight: float = 0.3,  # progress score 权重，0 = 纯 argmax
        rerank_mode: str = "trajectory",
        rerank_beam_size: int = 32,
        rerank_candidate_pool: int = 32,
        rerank_progress_topk: int = 4,
        rerank_model_weight: float = 0.25,
        rerank_route_weight: float = 0.15,
        rerank_safety_weight: float = 0.80,
        rerank_smooth_weight: float = 0.20,
        rerank_safety_first: bool = True,
        rerank_min_progress_keep: float = 0.70,
        rerank_log_anchor: bool = True,
        rerank_stable_first: bool = True,
        rerank_stable_progress_keep: float = 0.88,
        rerank_legacy_rescue: bool = True,
        rerank_pool_rescue: bool = True,
        rerank_pool_rescue_gain_ratio: float = 0.07,
        rerank_pool_rescue_comfort_gain_ratio: float = 0.12,
        rerank_pool_rescue_comfort_max: float = 0.04,
        rerank_comfort_first: bool = True,
        rerank_constrained: bool = False,
        rerank_max_route_penalty: float = 2.5,
        rerank_max_safety_penalty: float = 0.05,
        rerank_max_smooth_penalty: float = 2.5,
        sanitize_trajectory: bool = False,
        sanitize_xy_blend: float = 0.25,
        sanitize_speed_blend: float = 0.25,
        sanitize_max_speed: float = 14.0,
        sanitize_max_accel: float = 5.0,
        sanitize_max_decel: float = 6.0,
        sanitize_max_yaw_rate: float = 0.8,
    ):
        assert device in ("cpu", "cuda")
        if device == "cuda":
            assert torch.cuda.is_available(), "cuda not available"

        # DP 的 Config 要求 guidance_fn，我们不用 diffusion，传个 identity
        self._config = Config(args_file=args_file, guidance_fn=_identity_guidance)
        self._predictor_ckpt = predictor_ckpt
        self._tokenizer_ckpt = tokenizer_ckpt
        self._device = device

        self._rerank_k = rerank_k
        self._rerank_first_n = rerank_first_n
        self._rerank_progress_weight = rerank_progress_weight
        self._rerank_mode = rerank_mode
        self._rerank_beam_size = rerank_beam_size
        self._rerank_candidate_pool = rerank_candidate_pool
        self._rerank_progress_topk = rerank_progress_topk
        self._rerank_model_weight = rerank_model_weight
        self._rerank_route_weight = rerank_route_weight
        self._rerank_safety_weight = rerank_safety_weight
        self._rerank_smooth_weight = rerank_smooth_weight
        self._rerank_safety_first = str(rerank_safety_first).lower() not in ("0", "false", "no", "off")
        self._rerank_min_progress_keep = rerank_min_progress_keep
        self._rerank_log_anchor = str(rerank_log_anchor).lower() not in ("0", "false", "no", "off")
        self._rerank_stable_first = str(rerank_stable_first).lower() not in ("0", "false", "no", "off")
        self._rerank_stable_progress_keep = rerank_stable_progress_keep
        self._rerank_legacy_rescue = str(rerank_legacy_rescue).lower() not in ("0", "false", "no", "off")
        self._rerank_pool_rescue = str(rerank_pool_rescue).lower() not in ("0", "false", "no", "off")
        self._rerank_pool_rescue_gain_ratio = rerank_pool_rescue_gain_ratio
        self._rerank_pool_rescue_comfort_gain_ratio = rerank_pool_rescue_comfort_gain_ratio
        self._rerank_pool_rescue_comfort_max = rerank_pool_rescue_comfort_max
        self._rerank_comfort_first = str(rerank_comfort_first).lower() not in ("0", "false", "no", "off")
        self._rerank_constrained = str(rerank_constrained).lower() not in ("0", "false", "no", "off")
        self._rerank_max_route_penalty = rerank_max_route_penalty
        self._rerank_max_safety_penalty = rerank_max_safety_penalty
        self._rerank_max_smooth_penalty = rerank_max_smooth_penalty
        self._sanitize_trajectory = str(sanitize_trajectory).lower() not in ("0", "false", "no", "off")
        self._sanitize_xy_blend = sanitize_xy_blend
        self._sanitize_speed_blend = sanitize_speed_blend
        self._sanitize_max_speed = sanitize_max_speed
        self._sanitize_max_accel = sanitize_max_accel
        self._sanitize_max_decel = sanitize_max_decel
        self._sanitize_max_yaw_rate = sanitize_max_yaw_rate

        self._past_trajectory_sampling = past_trajectory_sampling
        self._future_trajectory_sampling = future_trajectory_sampling
        self._future_horizon = future_trajectory_sampling.time_horizon
        self._step_interval = (
            future_trajectory_sampling.time_horizon
            / future_trajectory_sampling.num_poses
        )

        self._predictor = None
        self._tokenizer = None
        self._data_processor = None

    # ------------------------------------------------------------------
    # AbstractPlanner 接口
    # ------------------------------------------------------------------

    def name(self) -> str:
        return "token_planner"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, init: PlannerInitialization) -> None:
        self._map_api = init.map_api
        self._route_roadblock_ids = init.route_roadblock_ids
        self._data_processor = DataProcessor(self._config)
        self._tokenizer = self._load_tokenizer(self._tokenizer_ckpt, self._device)
        self._predictor = self._load_predictor(self._predictor_ckpt, self._device)
        print(f"[TokenPlanner] predictor: {self._predictor_ckpt}")
        print(f"[TokenPlanner] tokenizer: {self._tokenizer_ckpt}")
        print(f"[TokenPlanner] device   : {self._device}")
        print(f"[TokenPlanner] rerank   : mode={self._rerank_mode} "
              f"first_n={self._rerank_first_n} k={self._rerank_k} "
              f"beam={self._rerank_beam_size} pool={self._rerank_candidate_pool} "
              f"progress_topk={self._rerank_progress_topk} "
              f"progress_w={self._rerank_progress_weight} "
              f"model_w={self._rerank_model_weight} route_w={self._rerank_route_weight} "
              f"safety_w={self._rerank_safety_weight} smooth_w={self._rerank_smooth_weight}")
        print(f"[TokenPlanner] safety  : first={self._rerank_safety_first} "
              f"min_progress_keep={self._rerank_min_progress_keep} "
              f"log_anchor={self._rerank_log_anchor} stable_first={self._rerank_stable_first} "
              f"stable_keep={self._rerank_stable_progress_keep} "
              f"legacy_rescue={self._rerank_legacy_rescue} "
              f"pool_rescue={self._rerank_pool_rescue} "
              f"pool_gain={self._rerank_pool_rescue_gain_ratio} "
              f"pool_comfort_gain={self._rerank_pool_rescue_comfort_gain_ratio} "
              f"pool_comfort_max={self._rerank_pool_rescue_comfort_max} "
              f"comfort_first={self._rerank_comfort_first}")
        print(f"[TokenPlanner] constrain: enabled={self._rerank_constrained} "
              f"max_route={self._rerank_max_route_penalty} "
              f"max_safety={self._rerank_max_safety_penalty} "
              f"max_smooth={self._rerank_max_smooth_penalty}")
        print(f"[TokenPlanner] sanitize : enabled={self._sanitize_trajectory} "
              f"xy_blend={self._sanitize_xy_blend} speed_blend={self._sanitize_speed_blend} "
              f"max_speed={self._sanitize_max_speed} max_accel={self._sanitize_max_accel} "
              f"max_decel={self._sanitize_max_decel} max_yaw_rate={self._sanitize_max_yaw_rate}")

    def compute_planner_trajectory(
        self, current_input: PlannerInput
    ) -> AbstractTrajectory:
        # 1) nuPlan input → DP-format inputs dict
        inputs: Dict[str, torch.Tensor] = self._data_processor.observation_adapter(
            current_input.history,
            list(current_input.traffic_light_data),
            self._map_api,
            self._route_roadblock_ids,
            self._device,
        )

        # 2) 字段名映射 + 补 route_valid（我们 npz 里把 route_lanes 简写成 route）
        batch = {
            "ego_current_state":     self._build_ego_current_state(
                current_input.history, self._device),
            "neighbor_agents_past":  inputs["neighbor_agents_past"],
            "static_objects":        inputs["static_objects"],
            "lanes":                 inputs["lanes"],
            "lanes_speed_limit":     inputs["lanes_speed_limit"],
            "lanes_has_speed_limit": inputs["lanes_has_speed_limit"],
            "route":                 inputs["route_lanes"],
        }
        route_xy = batch["route"][..., :2]
        batch["route_valid"] = (
            route_xy.abs().sum(dim=(-2, -1)) > 1e-3
        ).float()

        # 诊断：第一次调用时打印每个字段的 shape + 数值范围
        if not getattr(self, "_inputs_logged", False):
            print("\n[TokenPlanner.inputs] === SIM INPUT INSPECTION ===")
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    finite = torch.isfinite(v).all().item()
                    print(f"  {k:25s} shape={tuple(v.shape)} "
                          f"dtype={v.dtype} "
                          f"min={v.float().min().item():+.3f} "
                          f"max={v.float().max().item():+.3f} "
                          f"mean={v.float().mean().item():+.3f} "
                          f"finite={finite}")
            self._inputs_logged = True

        # 3) Task 4 model → token logits + 4) 解码（整段都关 grad，避免 numpy() 抛错）
        with torch.inference_mode():
            logits = self._predictor(batch)            # (1, 16, V)
            codebook = self._tokenizer.quantizer.codebook  # (V, emb_dim)
            in_mean = self._tokenizer.in_mean          # (15,)
            in_std = self._tokenizer.in_std            # (15,)

            # 3a) token / trajectory rerank（攻击 making_progress，同时保护安全与平滑）
            token_ids = self._select_tokens_with_rerank(
                logits[0], codebook, in_mean, in_std, batch)

            # 4) tokens → segments
            embs = codebook[token_ids]                 # (16, emb_dim)
            seg_norm = self._tokenizer.decoder(embs)   # (16, 15)
            segs_15 = (seg_norm * in_std + in_mean).cpu().numpy()
        segs = segs_15.reshape(16, 5, 3)               # (K, STEP, 3)

        # 5) rolling decode → (80, 3) ego-local trajectory
        traj_xyh = decode_to_trajectory(segs)          # numpy (80, 3)
        traj_xyh = np.nan_to_num(traj_xyh, nan=0.0, posinf=0.0, neginf=0.0)
        if self._sanitize_trajectory:
            traj_xyh = self._sanitize_traj_xyh(traj_xyh)

        # 6) (x, y, heading) → nuPlan Trajectory（自动转世界系，加速度等）
        states = transform_predictions_to_states(
            traj_xyh,
            current_input.history.ego_states,
            self._future_horizon,
            self._step_interval,
        )
        return InterpolatedTrajectory(trajectory=states)

    def _build_ego_current_state(self, history, device: str) -> torch.Tensor:
        """
        Match Task4 training cache format:
        [x, y, cos_h, sin_h, vx, vy, ax, ay, steering_angle, yaw_rate].
        In ego-centric current frame, x/y/heading are [0, 0, 1, 0].
        """
        ego_states = list(history.ego_states)
        current = ego_states[-1]
        prev = ego_states[-2] if len(ego_states) >= 2 else current

        state = np.zeros(10, dtype=np.float32)
        state[:4] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

        dyn = current.dynamic_car_state
        state[4] = dyn.rear_axle_velocity_2d.x
        state[5] = dyn.rear_axle_velocity_2d.y
        state[6] = dyn.rear_axle_acceleration_2d.x
        state[7] = dyn.rear_axle_acceleration_2d.y

        dt = (current.time_point.time_us - prev.time_point.time_us) * 1e-6
        if dt <= 1e-6:
            yaw_rate = 0.0
        else:
            angle_diff = current.rear_axle.heading - prev.rear_axle.heading
            angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi
            yaw_rate = angle_diff / dt

        cur_velocity = state[4]
        if abs(cur_velocity) < 0.2:
            steering_angle = 0.0
            yaw_rate = 0.0
        else:
            steering_angle = np.arctan(
                yaw_rate * get_pacifica_parameters().wheel_base / abs(cur_velocity)
            )
            steering_angle = np.clip(steering_angle, -2 / 3 * np.pi, 2 / 3 * np.pi)
            yaw_rate = np.clip(yaw_rate, -0.95, 0.95)

        state[8] = steering_angle
        state[9] = yaw_rate
        return torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

    # ------------------------------------------------------------------
    # Trajectory sanitization
    # ------------------------------------------------------------------

    @staticmethod
    def _moving_average_1d(values, weights):
        pad = len(weights) // 2
        padded = np.pad(values, (pad, pad), mode="edge")
        return np.convolve(padded, weights, mode="valid")

    def _sanitize_traj_xyh(self, traj):
        """
        Light post-processing before nuPlan state conversion.
        It preserves the selected single-shot token trajectory but removes local
        jitter that hurts comfort metrics.
        """
        traj = np.asarray(traj, dtype=np.float32).copy()
        if traj.shape[0] < 3:
            return traj

        dt = max(float(self._step_interval), 1e-3)
        weights = np.asarray([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
        weights = weights / weights.sum()

        xy = traj[:, :2]
        raw_final_x = float(xy[-1, 0])
        smooth_xy = np.stack([
            self._moving_average_1d(xy[:, 0], weights),
            self._moving_average_1d(xy[:, 1], weights),
        ], axis=-1)
        xy = (1.0 - float(self._sanitize_xy_blend)) * xy + float(self._sanitize_xy_blend) * smooth_xy

        prev_xy = np.zeros((1, 2), dtype=np.float32)
        dxy = np.diff(np.concatenate([prev_xy, xy], axis=0), axis=0)
        step_dist = np.linalg.norm(dxy, axis=-1)
        direction = dxy / np.maximum(step_dist[:, None], 1e-4)
        speed = step_dist / dt

        smooth_speed = self._moving_average_1d(speed, weights)
        speed = (
            (1.0 - float(self._sanitize_speed_blend)) * speed
            + float(self._sanitize_speed_blend) * smooth_speed
        )
        speed = np.clip(speed, 0.0, float(self._sanitize_max_speed))

        clipped_speed = np.zeros_like(speed)
        prev_speed = 0.0
        for i, target_speed in enumerate(speed):
            hi = prev_speed + float(self._sanitize_max_accel) * dt
            lo = max(0.0, prev_speed - float(self._sanitize_max_decel) * dt)
            clipped_speed[i] = np.clip(target_speed, lo, hi)
            prev_speed = clipped_speed[i]

        xy = np.cumsum(direction * clipped_speed[:, None] * dt, axis=0)

        motion_heading = np.zeros(traj.shape[0], dtype=np.float32)
        raw_heading = np.unwrap(traj[:, 2])
        motion_heading[0] = raw_heading[0]
        moving = clipped_speed > 0.2
        inferred = np.arctan2(direction[:, 1], direction[:, 0])
        for i in range(1, traj.shape[0]):
            motion_heading[i] = inferred[i] if moving[i] else motion_heading[i - 1]

        heading = 0.35 * raw_heading + 0.65 * np.unwrap(motion_heading)
        limited_heading = np.zeros_like(heading)
        limited_heading[0] = heading[0]
        max_dh = float(self._sanitize_max_yaw_rate) * dt
        for i in range(1, len(heading)):
            dh = (heading[i] - limited_heading[i - 1] + np.pi) % (2 * np.pi) - np.pi
            limited_heading[i] = limited_heading[i - 1] + np.clip(dh, -max_dh, max_dh)

        traj[:, :2] = xy
        traj[:, 2] = (limited_heading + np.pi) % (2 * np.pi) - np.pi

        if not getattr(self, "_sanitize_logged", False):
            raw_speed = step_dist / dt
            print(f"[TokenPlanner.sanitize] FIRST CALL: "
                  f"speed max {float(raw_speed.max()):.2f}->{float(clipped_speed.max()):.2f} "
                  f"final_x {raw_final_x:.2f}->{float(traj[-1, 0]):.2f}")
            self._sanitize_logged = True

        return traj

    # ------------------------------------------------------------------
    # Rerank
    # ------------------------------------------------------------------

    def _select_tokens_with_rerank(self, logits, codebook, in_mean, in_std, batch):
        """
        在前 self._rerank_first_n 个 token 的 top-k 内选择，后续 token 保持 argmax。

        Args:
            logits: (16, V)
            codebook: (V, emb_dim)
            in_mean, in_std: (15,) 每个 segment 维度的归一化统计
            batch: Task4 输入，用于 route/safety trajectory score

        Returns:
            token_ids: (16,) long
        """
        K = int(self._rerank_first_n)
        topk = int(self._rerank_k)
        w = float(self._rerank_progress_weight)
        mode = str(self._rerank_mode).lower()

        if K <= 0 or topk <= 1 or w <= 0:
            return logits.argmax(-1)

        if mode in ("none", "off", "argmax"):
            return logits.argmax(-1)
        if mode in ("token", "progress"):
            return self._select_tokens_with_token_rerank(logits, codebook, in_mean, in_std)
        if mode in ("trajectory", "traj", "full"):
            return self._select_tokens_with_trajectory_rerank(
                logits, codebook, in_mean, in_std, batch)

        if not getattr(self, "_rerank_mode_warned", False):
            print(f"[TokenPlanner.rerank] unknown mode={self._rerank_mode}, use trajectory")
            self._rerank_mode_warned = True
        return self._select_tokens_with_trajectory_rerank(
            logits, codebook, in_mean, in_std, batch)

    def _select_tokens_with_token_rerank(self, logits, codebook, in_mean, in_std, log=True):
        """旧版逐 token progress rerank，用于 ablation。"""
        K = min(int(self._rerank_first_n), logits.shape[0])
        topk = min(int(self._rerank_k), logits.shape[-1])
        w = float(self._rerank_progress_weight)

        token_ids = logits.argmax(-1)
        if K <= 0 or topk <= 1 or w <= 0:
            return token_ids

        log_probs = torch.log_softmax(logits[:K], dim=-1)      # (K, V)
        topk_vals, topk_ids = log_probs.topk(topk, dim=-1)     # (K, topk)

        # 解码所有候选的 segment，看 forward dx 大小
        flat_ids = topk_ids.reshape(-1)                        # (K*topk,)
        embs = codebook[flat_ids]                              # (K*topk, emb_dim)
        seg_norm = self._tokenizer.decoder(embs)               # (K*topk, 15)
        segs = (seg_norm * in_std + in_mean)                   # (K*topk, 15)
        segs = segs.reshape(K, topk, 5, 3)                     # (K, topk, 5, 3)

        # 每个候选的 forward 进度：5 帧 dx 的最后一帧（= 0.5s 内的前进位移）
        # 用最后一帧 dx（而不是 sum）更能反映"这段往前走了多远"
        progress_score = segs[..., -1, 0]                      # (K, topk)

        # 归一化（按每个 position 内的相对大小，避免不同 position 量纲不一致）
        p_min = progress_score.min(dim=-1, keepdim=True).values
        p_max = progress_score.max(dim=-1, keepdim=True).values
        p_norm = (progress_score - p_min) / (p_max - p_min + 1e-6)   # (K, topk) ∈ [0, 1]

        # 综合 score = log_prob + w * progress（log_prob 通常 -10~0，w*p 范围 0~w）
        combined = topk_vals + w * p_norm                      # (K, topk)
        best_idx = combined.argmax(dim=-1)                     # (K,)
        new_ids = topk_ids.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)  # (K,)

        # 诊断：第一次调用时打印 top-k 概率分布
        if log and not getattr(self, "_rerank_logged", False):
            old_ids = logits.argmax(-1)[:K]
            changed = (old_ids != new_ids).sum().item()
            print(f"[TokenPlanner.rerank:token] FIRST CALL: "
                  f"changed {changed}/{K} tokens | "
                  f"argmax={old_ids.tolist()[:4]}... → rerank={new_ids.tolist()[:4]}...")
            # 看 token 0 的 top-5 概率分布
            probs = torch.softmax(logits[0], dim=-1)
            top_p, top_i = probs.topk(10)
            print(f"  pos 0 top-10 tokens: {top_i.tolist()}")
            print(f"  pos 0 top-10 probs : {[round(p.item(), 4) for p in top_p]}")
            print(f"  entropy of pos 0  : {(-probs * (probs + 1e-9).log()).sum().item():.3f} "
                  f"(2048 random ≈ {np.log(2048):.3f})")
            self._rerank_logged = True

        token_ids[:K] = new_ids
        return token_ids

    def _select_tokens_with_trajectory_rerank(self, logits, codebook, in_mean, in_std, batch):
        """
        Beam 生成若干完整 token 序列，解码成 8s 轨迹后统一打分。
        只改前 K 个 token；每个位置使用高概率 token 和高前进 token 的并集。
        """
        K = min(int(self._rerank_first_n), logits.shape[0])
        log_topk = min(int(self._rerank_k), logits.shape[-1])
        pool_k = min(max(log_topk, int(self._rerank_candidate_pool)), logits.shape[-1])
        progress_topk = min(max(0, int(self._rerank_progress_topk)), pool_k)
        beam_size = max(1, int(self._rerank_beam_size))
        base_ids = logits.argmax(-1)

        if K <= 0 or log_topk <= 1 or float(self._rerank_progress_weight) <= 0:
            return base_ids

        log_probs = torch.log_softmax(logits[:K], dim=-1)
        pool_vals, pool_ids = log_probs.topk(pool_k, dim=-1)

        flat_ids = pool_ids.reshape(-1)
        embs = codebook[flat_ids]
        seg_norm = self._tokenizer.decoder(embs)
        segs = (seg_norm * in_std + in_mean).reshape(K, pool_k, 5, 3)
        progress_score = segs[..., -1, 0]
        p_min = progress_score.min(dim=-1, keepdim=True).values
        p_max = progress_score.max(dim=-1, keepdim=True).values
        p_norm = (progress_score - p_min) / (p_max - p_min + 1e-6)
        expand_vals = pool_vals + float(self._rerank_progress_weight) * p_norm

        per_pos_choices = []
        for pos in range(K):
            choice = list(range(log_topk))
            if progress_topk > 0:
                prog_idx = torch.topk(progress_score[pos], progress_topk).indices.tolist()
                choice.extend(int(i) for i in prog_idx)
            choice = sorted(set(choice), key=lambda i: float(expand_vals[pos, i].item()), reverse=True)
            per_pos_choices.append(choice)

        beams = [(tuple(), 0.0, 0.0)]
        for pos in range(K):
            expanded = []
            vals = expand_vals[pos]
            model_vals = pool_vals[pos]
            ids = pool_ids[pos]
            for prefix, score, model_score in beams:
                for j in per_pos_choices[pos]:
                    expanded.append((
                        prefix + (int(ids[j].item()),),
                        score + float(vals[j].item()),
                        model_score + float(model_vals[j].item()),
                    ))
            expanded.sort(key=lambda x: x[1], reverse=True)
            beams = expanded[:beam_size]

        forced_prefixes = set()
        if self._rerank_log_anchor:
            log_anchor_count = min(32, max(8, beam_size // 2))
            log_beams = [(tuple(), 0.0, 0.0)]
            for pos in range(K):
                expanded = []
                vals = expand_vals[pos]
                model_vals = pool_vals[pos]
                ids = pool_ids[pos]
                for prefix, score, model_score in log_beams:
                    for j in range(log_topk):
                        expanded.append((
                            prefix + (int(ids[j].item()),),
                            score + float(vals[j].item()),
                            model_score + float(model_vals[j].item()),
                        ))
                expanded.sort(key=lambda x: x[1], reverse=True)
                log_beams = expanded[:max(log_anchor_count, 1)]
            for prefix, expand_score, model_score in log_beams[:log_anchor_count]:
                forced_prefixes.add(prefix)
                beams.append((prefix, expand_score, model_score))

        base_prefix = tuple(int(x.item()) for x in base_ids[:K])
        forced_prefixes.add(base_prefix)
        if all(prefix != base_prefix for prefix, _, _ in beams):
            base_score = float(log_probs[torch.arange(K, device=logits.device),
                                         base_ids[:K]].sum().item())
            beams.append((base_prefix, base_score, base_score))

        token_seed = self._select_tokens_with_token_rerank(
            logits, codebook, in_mean, in_std, log=False)
        token_prefix = tuple(int(x.item()) for x in token_seed[:K])
        forced_prefixes.add(token_prefix)
        if all(prefix != token_prefix for prefix, _, _ in beams):
            token_model = float(log_probs[torch.arange(K, device=logits.device),
                                          token_seed[:K]].sum().item())
            token_expand = 0.0
            for pos, tok in enumerate(token_seed[:K]):
                match = pool_ids[pos] == tok
                if bool(match.any()):
                    token_expand += float(expand_vals[pos, match.nonzero()[0, 0]].item())
                else:
                    token_expand += float(log_probs[pos, tok].item())
            beams.append((token_prefix, token_expand, token_model))

        progress_prefix = tuple(
            int(pool_ids[pos, int(progress_score[pos].argmax().item())].item())
            for pos in range(K)
        )
        forced_prefixes.add(progress_prefix)
        if all(prefix != progress_prefix for prefix, _, _ in beams):
            progress_expand = 0.0
            progress_model = 0.0
            for pos, tok in enumerate(progress_prefix):
                match = pool_ids[pos] == tok
                idx = int(match.nonzero()[0, 0].item())
                progress_expand += float(expand_vals[pos, idx].item())
                progress_model += float(pool_vals[pos, idx].item())
            beams.append((progress_prefix, progress_expand, progress_model))

        # 去重，保持高 log-prob 的候选优先。
        unique = {}
        for prefix, expand_score, model_score in beams:
            if prefix not in unique or expand_score > unique[prefix][0]:
                unique[prefix] = (expand_score, model_score)
        forced = [(prefix, unique[prefix]) for prefix in forced_prefixes if prefix in unique]
        forced.sort(key=lambda x: x[1][0], reverse=True)
        regular = [
            item for item in sorted(unique.items(), key=lambda x: x[1][0], reverse=True)
            if item[0] not in forced_prefixes
        ]
        # Stable top-k anchors are an additive fallback, not a replacement for
        # the aggressive pool64 beam. Keep the full regular beam budget.
        beams = forced + regular[:beam_size]

        cand_tokens = []
        model_scores = []
        for prefix, (_, model_score) in beams:
            ids = base_ids.clone()
            ids[:K] = torch.as_tensor(prefix, dtype=torch.long, device=logits.device)
            cand_tokens.append(ids)
            model_scores.append(model_score / max(K, 1))
        cand_tokens = torch.stack(cand_tokens, dim=0)       # (C, 16)
        model_scores = np.asarray(model_scores, dtype=np.float32)

        embs = codebook[cand_tokens.reshape(-1)]
        seg_norm = self._tokenizer.decoder(embs)
        segs = (seg_norm * in_std + in_mean).reshape(cand_tokens.shape[0], 16, 15)
        traj = decode_to_trajectory_batch(segs.detach().cpu().numpy())
        traj = np.nan_to_num(traj, nan=0.0, posinf=0.0, neginf=0.0)

        progress = self._route_progress(traj, batch)
        route_penalty = self._route_penalty(traj, batch)
        safety_penalty = self._safety_penalty(traj, batch)
        comfort_penalty = self._comfort_penalty(traj, batch)
        raw_smooth_penalty = self._smoothness_penalty(traj, batch)
        smooth_penalty = raw_smooth_penalty + 4.0 * comfort_penalty
        base_idx = next((i for i, t in enumerate(cand_tokens)
                         if torch.equal(t, base_ids)), None)
        log_anchor_mask = self._log_topk_prefix_mask(cand_tokens[:, :K], pool_ids, log_topk)

        scores = (
            float(self._rerank_model_weight) * self._norm_feature(model_scores)
            + float(self._rerank_progress_weight) * self._norm_feature(progress)
            - float(self._rerank_route_weight) * self._norm_feature(route_penalty)
            - float(self._rerank_safety_weight) * self._norm_feature(safety_penalty)
            - float(self._rerank_smooth_weight) * self._norm_feature(smooth_penalty)
        )
        active_mask, active_label = self._candidate_mask(
            progress, route_penalty, safety_penalty, smooth_penalty, comfort_penalty, base_idx)
        stable_mask, stable_label = self._stable_anchor_mask(
            log_anchor_mask, progress, route_penalty, safety_penalty)
        if stable_mask is not None:
            active_mask, active_label = stable_mask, stable_label
            scores = self._stable_anchor_scores(
                model_scores, progress, route_penalty, safety_penalty, raw_smooth_penalty)
        if active_mask is not None:
            scores = np.where(active_mask, scores, -1e9)
        best = int(np.argmax(scores))
        anchor_idx = self._maybe_select_log_anchor(
            best,
            log_anchor_mask,
            model_scores,
            progress,
            route_penalty,
            safety_penalty,
            raw_smooth_penalty,
            comfort_penalty,
        )
        anchor_used = anchor_idx is not None
        if anchor_idx is not None:
            best = anchor_idx
        pool_idx = self._maybe_select_pool_rescue(
            best,
            model_scores,
            progress,
            route_penalty,
            safety_penalty,
            raw_smooth_penalty,
            comfort_penalty,
        )
        pool_used = pool_idx is not None
        if pool_idx is not None:
            best = pool_idx

        if not getattr(self, "_rerank_logged", False):
            old = base_ids[:K]
            new = cand_tokens[best, :K]
            changed = (old != new).sum().item()
            print(f"[TokenPlanner.rerank:trajectory] FIRST CALL: "
                  f"candidates={cand_tokens.shape[0]} changed {changed}/{K} tokens | "
                  f"argmax={old.tolist()[:4]}... → rerank={new.tolist()[:4]}...")
            if active_mask is not None:
                print(f"  constraints: tier={active_label} "
                      f"kept={int(active_mask.sum())}/{len(active_mask)}")
            if anchor_used:
                print("  log-anchor rescue applied")
            if pool_used:
                print("  pool rescue applied")
            print("  best score parts: "
                  f"model={model_scores[best]:+.3f} "
                  f"progress={progress[best]:+.2f} "
                  f"route={route_penalty[best]:.2f} "
                  f"safety={safety_penalty[best]:.2f} "
                  f"smooth={smooth_penalty[best]:.2f} "
                  f"comfort={comfort_penalty[best]:.2f} "
                  f"score={scores[best]:+.3f}")
            if base_idx is not None and base_idx != best:
                print("  argmax score parts: "
                      f"model={model_scores[base_idx]:+.3f} "
                      f"progress={progress[base_idx]:+.2f} "
                      f"route={route_penalty[base_idx]:.2f} "
                      f"safety={safety_penalty[base_idx]:.2f} "
                      f"smooth={smooth_penalty[base_idx]:.2f} "
                      f"comfort={comfort_penalty[base_idx]:.2f} "
                      f"score={scores[base_idx]:+.3f}")
            self._rerank_logged = True

        return cand_tokens[best]

    def _candidate_mask(self, progress, route_penalty, safety_penalty,
                        smooth_penalty, comfort_penalty, base_idx):
        if not self._rerank_safety_first and not self._rerank_constrained:
            return None, "off"

        route_thr = float(self._rerank_max_route_penalty)
        safety_thr = float(self._rerank_max_safety_penalty)
        smooth_thr = float(self._rerank_max_smooth_penalty)
        comfort_ok = comfort_penalty <= 0.03
        smooth_ok = smooth_penalty <= smooth_thr

        tiers = [
            ("safe_route_comfort", (
                (safety_penalty <= safety_thr)
                & (route_penalty <= route_thr)
                & comfort_ok
                & smooth_ok
            )),
            ("safe_route_relaxed_comfort", (
                (safety_penalty <= safety_thr)
                & (route_penalty <= route_thr * 1.50)
                & comfort_ok
                & (smooth_penalty <= smooth_thr * 1.5)
            )),
            ("safe_route_wide_comfort", (
                (safety_penalty <= safety_thr)
                & (route_penalty <= route_thr * 2.0)
                & comfort_ok
                & (smooth_penalty <= smooth_thr * 2.0)
            )),
            ("safe_route", (
                (safety_penalty <= safety_thr)
                & (route_penalty <= route_thr)
            )),
            ("safe_route_relaxed", (
                (safety_penalty <= safety_thr)
                & (route_penalty <= route_thr * 1.50)
            )),
            ("safe_route_wide", (
                (safety_penalty <= safety_thr)
                & (route_penalty <= route_thr * 2.0)
            )),
            ("safe_best", safety_penalty <= safety_thr),
        ]
        global_best_progress = float(np.max(progress))
        comfort_tiers = tiers[:3]
        safety_tiers = tiers[3:]
        if self._rerank_comfort_first:
            for label, mask in comfort_tiers:
                if bool(mask.any()):
                    tier_best = float(np.max(progress[mask]))
                    if tier_best >= global_best_progress * float(self._rerank_min_progress_keep):
                        return self._keep_high_progress(mask, progress), label

            comfort_fallback = None
            for label, mask in comfort_tiers:
                if bool(mask.any()):
                    tier_best = float(np.max(progress[mask]))
                    if comfort_fallback is None or tier_best > comfort_fallback[2]:
                        comfort_fallback = (label, mask, tier_best)
            if comfort_fallback is not None and comfort_fallback[2] >= global_best_progress * 0.65:
                label, mask, _ = comfort_fallback
                return self._keep_high_progress(mask, progress), f"{label}_low_progress"

        for label, mask in safety_tiers:
            if bool(mask.any()):
                tier_best = float(np.max(progress[mask]))
                if tier_best >= global_best_progress * float(self._rerank_min_progress_keep):
                    return self._keep_high_progress(mask, progress), label

        fallback = None
        for label, mask in safety_tiers:
            if bool(mask.any()):
                tier_best = float(np.max(progress[mask]))
                if fallback is None or tier_best > fallback[2]:
                    fallback = (label, mask, tier_best)
        if fallback is not None:
            label, mask, _ = fallback
            return self._keep_high_progress(mask, progress), f"{label}_low_progress"

        if base_idx is not None:
            fallback = np.zeros_like(progress, dtype=bool)
            fallback[int(base_idx)] = True
            return fallback, "argmax_fallback"
        return None, "relaxed"

    def _keep_high_progress(self, mask, progress):
        keep_ratio = float(self._rerank_min_progress_keep)
        if keep_ratio <= 0:
            return mask

        best_progress = float(np.max(progress[mask]))
        if best_progress <= 1e-3:
            return mask

        keep = mask & (progress >= best_progress * keep_ratio)
        if bool(keep.any()):
            return keep
        return mask

    def _log_topk_prefix_mask(self, cand_prefixes, pool_ids, log_topk):
        top_ids = pool_ids[:, :log_topk]
        mask = []
        for prefix in cand_prefixes:
            ok = True
            for pos, tok in enumerate(prefix):
                if not bool((top_ids[pos] == tok).any()):
                    ok = False
                    break
            mask.append(ok)
        return np.asarray(mask, dtype=bool)

    def _stable_anchor_mask(
        self,
        log_anchor_mask,
        progress,
        route_penalty,
        safety_penalty,
    ):
        if not (self._rerank_log_anchor and self._rerank_stable_first):
            return None, "off"

        route_thr = float(self._rerank_max_route_penalty)
        safety_thr = float(self._rerank_max_safety_penalty)
        valid = (
            log_anchor_mask
            & (safety_penalty <= max(safety_thr * 6.0, 0.30))
            & (route_penalty <= route_thr * 2.0)
        )
        if not bool(valid.any()):
            return None, "off"

        global_best = float(np.max(progress))
        stable_best = float(np.max(progress[valid]))
        if stable_best < global_best * float(self._rerank_stable_progress_keep):
            return None, "off"

        keep = valid & (progress >= stable_best * float(self._rerank_min_progress_keep))
        if bool(keep.any()):
            return keep, "stable_log_anchor"
        return valid, "stable_log_anchor"

    def _stable_anchor_scores(self, model_scores, progress, route_penalty,
                              safety_penalty, raw_smooth_penalty):
        return (
            0.25 * self._norm_feature(model_scores)
            + 0.30 * self._norm_feature(progress)
            - 0.05 * self._norm_feature(route_penalty)
            - 0.30 * self._norm_feature(safety_penalty)
            - 0.02 * self._norm_feature(raw_smooth_penalty)
        )

    def _maybe_select_log_anchor(
        self,
        best_idx,
        log_anchor_mask,
        model_scores,
        progress,
        route_penalty,
        safety_penalty,
        smooth_penalty,
        comfort_penalty,
    ):
        if (
            not self._rerank_log_anchor
            or not self._rerank_legacy_rescue
            or not bool(log_anchor_mask.any())
        ):
            return None

        route_thr = float(self._rerank_max_route_penalty)
        safety_thr = float(self._rerank_max_safety_penalty)
        strict_valid = (
            log_anchor_mask
            & (route_penalty <= route_thr * 1.5)
            & (safety_penalty <= max(safety_thr * 10.0, 0.50))
        )
        relaxed_valid = (
            log_anchor_mask
            & (route_penalty <= route_thr * 2.0)
            & (safety_penalty <= max(safety_thr * 20.0, 1.0))
        )
        valid = strict_valid if bool(strict_valid.any()) else relaxed_valid
        if not bool(valid.any()):
            return None

        stable_scores = self._legacy_rescue_scores(
            model_scores, progress, route_penalty, safety_penalty, smooth_penalty)
        stable_scores = np.where(valid, stable_scores, -1e9)
        anchor_idx = int(np.argmax(stable_scores))

        best_progress = float(progress[best_idx])
        anchor_progress = float(progress[anchor_idx])
        global_progress = max(float(np.max(progress)), 1.0)
        progress_gain = anchor_progress - best_progress
        enough_gain = progress_gain >= max(1.5, 0.08 * global_progress)
        clear_low_progress = anchor_progress >= best_progress * 1.12
        rescues_uncomfortable = (
            comfort_penalty[best_idx] > 0.03
            and anchor_progress >= best_progress * 0.90
        )
        if (enough_gain and clear_low_progress) or rescues_uncomfortable:
            return anchor_idx
        return None

    def _maybe_select_pool_rescue(
        self,
        best_idx,
        model_scores,
        progress,
        route_penalty,
        safety_penalty,
        raw_smooth_penalty,
        comfort_penalty,
    ):
        if not self._rerank_pool_rescue:
            return None

        route_thr = float(self._rerank_max_route_penalty)
        safety_thr = float(self._rerank_max_safety_penalty)
        best_comfort_ok = comfort_penalty[best_idx] <= 0.03

        strict_valid = (
            (route_penalty <= route_thr * 1.25)
            & (safety_penalty <= max(safety_thr * 8.0, 0.40))
        )
        relaxed_valid = (
            (route_penalty <= route_thr * 1.75)
            & (safety_penalty <= max(safety_thr * 12.0, 0.60))
        )
        if best_comfort_ok:
            comfort_max = max(float(self._rerank_pool_rescue_comfort_max), 0.0)
            strict_valid &= comfort_penalty <= comfort_max
            relaxed_valid &= comfort_penalty <= max(comfort_max * 1.5, comfort_max + 0.02)

        valid = strict_valid if bool(strict_valid.any()) else relaxed_valid
        if not bool(valid.any()):
            return None

        rescue_scores = self._pool_rescue_scores(
            model_scores, progress, route_penalty, safety_penalty, raw_smooth_penalty)
        rescue_scores = np.where(valid, rescue_scores, -1e9)
        idx = int(np.argmax(rescue_scores))

        best_progress = float(progress[best_idx])
        candidate_progress = float(progress[idx])
        global_progress = max(float(np.max(progress)), 1.0)
        progress_gain = candidate_progress - best_progress
        gain_ratio = float(self._rerank_pool_rescue_gain_ratio)
        if best_comfort_ok:
            gain_ratio = max(gain_ratio, float(self._rerank_pool_rescue_comfort_gain_ratio))
            enough_gain = progress_gain >= max(4.0, gain_ratio * global_progress)
            clear_low_progress = candidate_progress >= best_progress * 1.12
        else:
            enough_gain = progress_gain >= max(1.5, gain_ratio * global_progress)
            clear_low_progress = candidate_progress >= best_progress * 1.08
        uncomfortable_gain = (
            not best_comfort_ok
            and progress_gain >= max(1.0, 0.05 * global_progress)
            and candidate_progress >= best_progress * 1.05
        )
        if (enough_gain and clear_low_progress) or uncomfortable_gain:
            return idx
        return None

    def _legacy_rescue_scores(self, model_scores, progress, route_penalty,
                              safety_penalty, raw_smooth_penalty):
        return (
            0.08 * self._norm_feature(model_scores)
            + 0.75 * self._norm_feature(progress)
            - 0.08 * self._norm_feature(route_penalty)
            - 0.08 * self._norm_feature(safety_penalty)
            - 0.01 * self._norm_feature(raw_smooth_penalty)
        )

    def _pool_rescue_scores(self, model_scores, progress, route_penalty,
                            safety_penalty, raw_smooth_penalty):
        return (
            0.05 * self._norm_feature(model_scores)
            + 0.85 * self._norm_feature(progress)
            - 0.10 * self._norm_feature(route_penalty)
            - 0.10 * self._norm_feature(safety_penalty)
            - 0.02 * self._norm_feature(raw_smooth_penalty)
        )

    @staticmethod
    def _norm_feature(values):
        values = np.asarray(values, dtype=np.float32)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        v_min = float(values.min())
        v_max = float(values.max())
        if v_max - v_min < 1e-6:
            return np.zeros_like(values, dtype=np.float32)
        return (values - v_min) / (v_max - v_min + 1e-6)

    def _route_path(self, batch):
        route = batch.get("route")
        if route is None:
            return None

        route_xy = route[0, ..., :2].detach().float().cpu().numpy()
        route_valid = batch.get("route_valid")
        if route_valid is not None:
            valid_poly = route_valid[0].detach().float().cpu().numpy() > 0.5
            valid = np.repeat(valid_poly[:, None], route_xy.shape[1], axis=1)
        else:
            valid = np.linalg.norm(route_xy, axis=-1) > 1e-3

        points = route_xy[valid]
        points = points[np.isfinite(points).all(axis=-1)]
        if points.shape[0] < 2:
            return None

        diffs = points[1:] - points[:-1]
        seg_len = np.linalg.norm(diffs, axis=-1)
        valid_seg = (seg_len > 0.2) & (seg_len < 8.0)
        if not np.any(valid_seg):
            return None

        s = np.zeros(points.shape[0], dtype=np.float32)
        s[1:] = np.cumsum(np.where(valid_seg, seg_len, 0.0)).astype(np.float32)
        return points.astype(np.float32), s, valid_seg

    def _project_to_route(self, xy, path):
        points, s, valid_seg = path
        p0 = points[:-1][valid_seg]
        p1 = points[1:][valid_seg]
        seg = p1 - p0
        seg_len = np.linalg.norm(seg, axis=-1)
        seg_len2 = np.maximum(seg_len ** 2, 1e-6)
        s0 = s[:-1][valid_seg]

        q = xy.reshape(-1, 2).astype(np.float32)
        rel = q[:, None, :] - p0[None, :, :]
        t = np.clip((rel * seg[None, :, :]).sum(axis=-1) / seg_len2[None, :], 0.0, 1.0)
        proj = p0[None, :, :] + t[..., None] * seg[None, :, :]
        dist2 = ((q[:, None, :] - proj) ** 2).sum(axis=-1)
        idx = dist2.argmin(axis=1)
        route_s = s0[idx] + t[np.arange(q.shape[0]), idx] * seg_len[idx]
        route_d = np.sqrt(np.maximum(dist2[np.arange(q.shape[0]), idx], 0.0))
        return route_s.reshape(xy.shape[:-1]), route_d.reshape(xy.shape[:-1])

    def _route_progress(self, traj, batch):
        path = self._route_path(batch)
        if path is None:
            return traj[:, -1, 0]

        sampled = traj[:, ::5, :2]
        origin = np.zeros((1, 2), dtype=np.float32)
        s0, _ = self._project_to_route(origin, path)
        s_traj, d_traj = self._project_to_route(sampled, path)
        progress = np.maximum(s_traj.max(axis=1) - float(s0[0]), 0.0)

        # 如果候选已经明显偏离 route，不让远处误投影虚高 progress。
        far = np.percentile(d_traj, 75, axis=1) > float(self._rerank_max_route_penalty) * 1.5
        progress = np.where(far, progress * 0.5, progress)
        return progress.astype(np.float32)

    def _route_penalty(self, traj, batch):
        path = self._route_path(batch)
        if path is None:
            return np.percentile(np.abs(traj[..., 1]), 90, axis=1)

        sampled = traj[:, ::5, :2]
        _, dist = self._project_to_route(sampled, path)
        p90 = np.percentile(dist, 90, axis=1)
        pmax = np.max(dist, axis=1)
        return p90 + 0.25 * np.maximum(pmax - float(self._rerank_max_route_penalty), 0.0)

    def _safety_penalty(self, traj, batch):
        nbr = batch.get("neighbor_agents_past")
        if nbr is None:
            return np.zeros(traj.shape[0], dtype=np.float32)

        nbr = nbr[0, :, -1, :8].detach().float().cpu().numpy()
        valid = np.isfinite(nbr).all(axis=-1) & (np.linalg.norm(nbr[:, :2], axis=-1) > 1e-3)
        valid &= np.linalg.norm(nbr[:, :2], axis=-1) < 80.0
        if not np.any(valid):
            return np.zeros(traj.shape[0], dtype=np.float32)

        nbr = nbr[valid]
        pos = nbr[:, :2]
        vel = nbr[:, 4:6]
        nbr_w = np.clip(nbr[:, 6], 0.5, 3.0)
        nbr_l = np.clip(nbr[:, 7], 0.5, 8.0)

        veh = get_pacifica_parameters()
        ego_half_l = float(veh.half_length)
        ego_half_w = float(veh.half_width)
        nbr_half_l = nbr_l * 0.5
        nbr_half_w = nbr_w * 0.5

        times = (np.arange(traj.shape[1], dtype=np.float32) + 1.0) * float(self._step_interval)
        nbr_xy = pos[:, None, :] + vel[:, None, :] * times[None, :, None]

        ego_xy = traj[:, :, :2]
        diff = ego_xy[:, None, :, :] - nbr_xy[None, :, :, :]
        long_clear = np.abs(diff[..., 0]) - (ego_half_l + nbr_half_l[None, :, None] + 0.7)
        lat_clear = np.abs(diff[..., 1]) - (ego_half_w + nbr_half_w[None, :, None] + 0.4)

        overlap = np.maximum(-long_clear, 0.0) * np.maximum(-lat_clear, 0.0)
        near = (
            np.maximum(3.0 - long_clear, 0.0) / 3.0
            * np.maximum(1.5 - lat_clear, 0.0) / 1.5
        )

        dt = max(float(self._step_interval), 1e-3)
        dxy = np.diff(np.concatenate([np.zeros_like(ego_xy[:, :1]), ego_xy], axis=1), axis=1)
        ego_speed = np.linalg.norm(dxy, axis=-1) / dt

        rel = nbr_xy[None, :, :, :] - ego_xy[:, None, :, :]
        ahead = rel[..., 0] > -1.0
        lat_gate = np.maximum(2.0 - np.abs(rel[..., 1]), 0.0) / 2.0
        desired_gap = (
            ego_half_l
            + nbr_half_l[None, :, None]
            + 1.0
            + 0.35 * ego_speed[:, None, :]
        )
        gap_violation = np.maximum(desired_gap - rel[..., 0], 0.0) / np.maximum(desired_gap, 1e-3)
        lead = gap_violation * lat_gate * ahead

        return (overlap + 0.25 * near + 0.75 * lead).max(axis=(1, 2))

    def _longitudinal_accel(self, traj, batch=None):
        dt = max(float(self._step_interval), 1e-3)
        xy = traj[..., :2]
        dxy = np.diff(np.concatenate([np.zeros_like(xy[:, :1]), xy], axis=1), axis=1)
        forward_speed = dxy[..., 0] / dt
        if batch is not None and "ego_current_state" in batch:
            cur_vx = float(batch["ego_current_state"][0, 4].detach().float().cpu().item())
        else:
            cur_vx = 0.0
        speed_for_accel = np.concatenate(
            [np.full_like(forward_speed[:, :1], cur_vx), forward_speed], axis=1)
        return np.diff(speed_for_accel, axis=1) / dt

    def _comfort_penalty(self, traj, batch=None):
        lon_accel = self._longitudinal_accel(traj, batch)
        accel_excess = (
            np.maximum(lon_accel - 2.35, 0.0)
            + np.maximum(-lon_accel - 3.95, 0.0)
        )
        return (accel_excess.max(axis=1) + 0.10 * accel_excess.mean(axis=1)).astype(np.float32)

    def _smoothness_penalty(self, traj, batch=None):
        dt = float(self._step_interval)
        xy = traj[..., :2]
        dxy = np.diff(np.concatenate([np.zeros_like(xy[:, :1]), xy], axis=1), axis=1)
        speed = np.linalg.norm(dxy, axis=-1) / max(dt, 1e-3)
        lon_accel = self._longitudinal_accel(traj, batch)
        accel = np.diff(speed, axis=1) / max(dt, 1e-3)
        jerk = np.diff(accel, axis=1) / max(dt, 1e-3)
        heading = np.unwrap(traj[..., 2], axis=1)
        yaw_rate = np.diff(heading, axis=1) / max(dt, 1e-3)
        yaw_accel = np.diff(yaw_rate, axis=1) / max(dt, 1e-3)
        accel_excess = np.maximum(np.abs(accel) - 4.0, 0.0)
        lon_accel_excess = (
            np.maximum(lon_accel - 2.35, 0.0)
            + np.maximum(-lon_accel - 3.95, 0.0)
        )
        jerk_excess = np.maximum(np.abs(jerk) - 8.0, 0.0)
        yaw_excess = np.maximum(np.abs(yaw_rate) - 0.8, 0.0)
        yaw_accel_excess = np.maximum(np.abs(yaw_accel) - 4.0, 0.0)
        speed_excess = np.maximum(speed - float(self._sanitize_max_speed), 0.0)
        reverse_penalty = np.maximum(-dxy[..., 0], 0.0).mean(axis=1)
        return (
            accel_excess.mean(axis=1)
            + 0.20 * accel_excess.max(axis=1)
            + 0.50 * lon_accel_excess.mean(axis=1)
            + 0.50 * lon_accel_excess.max(axis=1)
            + 0.05 * jerk_excess.max(axis=1)
            + 0.50 * yaw_excess.mean(axis=1)
            + 0.20 * yaw_excess.max(axis=1)
            + 0.05 * yaw_accel_excess.max(axis=1)
            + 0.25 * speed_excess.max(axis=1)
            + 0.50 * reverse_penalty
        )

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------

    def _load_tokenizer(self, ckpt_path: str, device: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model.to(device)

    def _load_predictor(self, ckpt_path: str, device: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = ckpt["args"]
        # 这里的 shape 默认值要跟训练时的数据 shape 一致（来自 nuPlan 标准 npz）
        cfg = EncoderConfig(
            hidden_dim=a["hidden_dim"],
            agent_num=32,
            static_objects_num=5,
            static_objects_state_dim=10,
            lane_num=70,
            lane_len=20,
            time_len=21,
            encoder_drop_path_rate=a["dropout"],
            encoder_depth=a["encoder_depth"],
            num_heads=a["num_heads"],
            device=device,
        )
        model = DPTokenHeadModel(
            cfg=cfg,
            state_dim=10, lane_f=12,
            k_tokens=16, vocab_size=ckpt["vocab_size"],
            num_attn_layers=a["num_attn_layers"],
            head_type=a.get("head_type", "mlp"),
            future_layers=a.get("future_layers", 2),
            dropout=a["dropout"],
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model.to(device)

    # ------------------------------------------------------------------
    # pickle 支持（SimulationLogCallback 会 pickle planner）
    # ------------------------------------------------------------------

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_map_api", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._map_api = None
