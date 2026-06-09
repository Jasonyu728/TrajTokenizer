#!/usr/bin/env bash
# nuPlan closed-loop sim runner for TokenPlanner（复用 DP 的 sim 接口，模型/tokenizer 是我们自己的）
#
# 需要的环境变量：
#   NUPLAN_DEVKIT_ROOT  nuplan-devkit 安装目录
#   NUPLAN_DATA_ROOT    nuPlan dataset 根目录
#   NUPLAN_MAPS_ROOT    地图目录
#   NUPLAN_EXP_ROOT     sim 输出目录
#   DP_ROOT             Diffusion-Planner project root（复用 DataProcessor / Config）
#   TT_ROOT             TrajTokenizer 项目根
#
# 用例（在 TrajTokenizer 根目录运行）：
#   bash part_b/task5_sim/run_sim.sh

set -e

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HYDRA_FULL_ERROR=1

# PyTorch 自带的 CUDA 库（解决 libnvrtc 找不到的问题）
_torch_lib=$(python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))" 2>/dev/null)
if [ -n "$_torch_lib" ]; then
    export LD_LIBRARY_PATH="$_torch_lib:${LD_LIBRARY_PATH}"
fi

###################################
# User configuration
###################################

: "${TT_ROOT:=$(cd "$(dirname "$0")/../.." && pwd)}"
export TT_ROOT

: "${NUPLAN_DEVKIT_ROOT:?need to export NUPLAN_DEVKIT_ROOT}"
: "${NUPLAN_DATA_ROOT:?need to export NUPLAN_DATA_ROOT}"
: "${NUPLAN_MAPS_ROOT:?need to export NUPLAN_MAPS_ROOT}"
: "${NUPLAN_EXP_ROOT:?need to export NUPLAN_EXP_ROOT}"
: "${DP_ROOT:?need to export DP_ROOT}"
: "${DP_ARGS_FILE:?need to export DP_ARGS_FILE pointing to a DP training args.json (e.g. yzy_output/training_log/<exp>/<ts>/args.json)}"

# 拼 PYTHONPATH：TrajTokenizer + DP + nuplan-devkit
export PYTHONPATH="$TT_ROOT:$DP_ROOT:$NUPLAN_DEVKIT_ROOT:$PYTHONPATH"

# 数据集 split
SPLIT="${SPLIT:-val14}"
CHALLENGE="closed_loop_nonreactive_agents"

# Checkpoints are not stored in this public repository. Point these variables to
# local files or downloaded release assets before running closed-loop sim.
PREDICTOR_CKPT="${PREDICTOR_CKPT:-$TT_ROOT/part_b/task4_dp_encoder/runs/seq_head_ddp/best.pt}"
TOKENIZER_CKPT="${TOKENIZER_CKPT:-$TT_ROOT/part_a/runs/vqvae_huge_k2048/best.pt}"

case "$SPLIT" in
    val14|val50|val100)
        SCENARIO_BUILDER="nuplan"
        ;;
    *)
        SCENARIO_BUILDER="nuplan_challenge"
        ;;
esac

if [ "$SCENARIO_BUILDER" = "nuplan_challenge" ] && [ ! -d "$NUPLAN_DATA_ROOT/nuplan-v1.1/test" ]; then
    echo "[run_sim][error] SPLIT=$SPLIT uses scenario_builder=nuplan_challenge, which requires:"
    echo "  $NUPLAN_DATA_ROOT/nuplan-v1.1/test"
    echo "but this directory does not exist. Install/copy the nuPlan test split, or use SPLIT=val14."
    exit 2
fi

PLANNER="token_planner"
BRANCH_NAME="trajtokenizer_sim"
TS=$(TZ='Asia/Shanghai' date "+%Y-%m-%d-%H-%M-%S")
EXP_UID="$PLANNER/$SPLIT/$BRANCH_NAME/$TS"

# Hydra search path：让 hydra 能找到我们的 token_planner.yaml
TASK5_CFG_DIR="$TT_ROOT/part_b/task5_sim/config"

echo "[run_sim] predictor: $PREDICTOR_CKPT"
echo "[run_sim] tokenizer: $TOKENIZER_CKPT"
echo "[run_sim] DP args  : $DP_ARGS_FILE"
echo "[run_sim] exp_uid  : $EXP_UID"
echo "[run_sim] worker   : ${SIM_WORKER:-ray_distributed}"
echo "[run_sim] gpu/sim  : ${GPU_PER_SIM:-0.2}"
echo "[run_sim] runtime : threads=${THREADS_PER_NODE:-48} verbose=${SIM_VERBOSE:-false} progress_bar=${SIM_PROGRESS_BAR:-false} cuda=${CUDA_VISIBLE_DEVICES}"
echo "[run_sim] rerank   : mode=${RERANK_MODE:-trajectory} N=${RERANK_N:-4} K=${RERANK_K:-5} W=${RERANK_W:-0.3} beam=${RERANK_BEAM:-32} pool=${RERANK_POOL:-32} progress_topk=${RERANK_PROGRESS_TOPK:-4}"
echo "[run_sim] rerank w : model=${RERANK_MODEL_W:-0.25} route=${RERANK_ROUTE_W:-0.15} safety=${RERANK_SAFETY_W:-0.80} smooth=${RERANK_SMOOTH_W:-0.20}"
echo "[run_sim] safety  : first=${RERANK_SAFETY_FIRST:-true} min_progress_keep=${RERANK_MIN_PROGRESS_KEEP:-0.70} log_anchor=${RERANK_LOG_ANCHOR:-true} stable_first=${RERANK_STABLE_FIRST:-true} stable_keep=${RERANK_STABLE_KEEP:-0.88} legacy_rescue=${RERANK_LEGACY_RESCUE:-true} pool_rescue=${RERANK_POOL_RESCUE:-true} pool_gain=${RERANK_POOL_GAIN:-0.07} pool_comfort_gain=${RERANK_POOL_COMFORT_GAIN:-0.12} pool_comfort_max=${RERANK_POOL_COMFORT_MAX:-0.04} comfort_first=${RERANK_COMFORT_FIRST:-true}"
echo "[run_sim] constrain: enabled=${RERANK_CONSTRAINED:-false} max_route=${RERANK_MAX_ROUTE:-2.5} max_safety=${RERANK_MAX_SAFETY:-0.05} max_smooth=${RERANK_MAX_SMOOTH:-2.5}"
echo "[run_sim] sanitize : enabled=${SANITIZE_TRAJ:-false} xy=${SANITIZE_XY_BLEND:-0.25} speed=${SANITIZE_SPEED_BLEND:-0.25} max_v=${SANITIZE_MAX_SPEED:-14.0} max_a=${SANITIZE_MAX_ACCEL:-5.0} max_d=${SANITIZE_MAX_DECEL:-6.0} max_yaw=${SANITIZE_MAX_YAW_RATE:-0.8}"

python "$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py" \
    +simulation="$CHALLENGE" \
    planner="$PLANNER" \
    "++planner.token_planner.args_file=$DP_ARGS_FILE" \
    "++planner.token_planner.predictor_ckpt=$PREDICTOR_CKPT" \
    "++planner.token_planner.tokenizer_ckpt=$TOKENIZER_CKPT" \
    "++planner.token_planner.rerank_mode=${RERANK_MODE:-trajectory}" \
    "++planner.token_planner.rerank_first_n=${RERANK_N:-4}" \
    "++planner.token_planner.rerank_k=${RERANK_K:-5}" \
    "++planner.token_planner.rerank_progress_weight=${RERANK_W:-0.3}" \
    "++planner.token_planner.rerank_beam_size=${RERANK_BEAM:-32}" \
    "++planner.token_planner.rerank_candidate_pool=${RERANK_POOL:-32}" \
    "++planner.token_planner.rerank_progress_topk=${RERANK_PROGRESS_TOPK:-4}" \
    "++planner.token_planner.rerank_model_weight=${RERANK_MODEL_W:-0.25}" \
    "++planner.token_planner.rerank_route_weight=${RERANK_ROUTE_W:-0.15}" \
    "++planner.token_planner.rerank_safety_weight=${RERANK_SAFETY_W:-0.80}" \
    "++planner.token_planner.rerank_smooth_weight=${RERANK_SMOOTH_W:-0.20}" \
    "++planner.token_planner.rerank_safety_first=${RERANK_SAFETY_FIRST:-true}" \
    "++planner.token_planner.rerank_min_progress_keep=${RERANK_MIN_PROGRESS_KEEP:-0.70}" \
    "++planner.token_planner.rerank_log_anchor=${RERANK_LOG_ANCHOR:-true}" \
    "++planner.token_planner.rerank_stable_first=${RERANK_STABLE_FIRST:-true}" \
    "++planner.token_planner.rerank_stable_progress_keep=${RERANK_STABLE_KEEP:-0.88}" \
    "++planner.token_planner.rerank_legacy_rescue=${RERANK_LEGACY_RESCUE:-true}" \
    "++planner.token_planner.rerank_pool_rescue=${RERANK_POOL_RESCUE:-true}" \
    "++planner.token_planner.rerank_pool_rescue_gain_ratio=${RERANK_POOL_GAIN:-0.07}" \
    "++planner.token_planner.rerank_pool_rescue_comfort_gain_ratio=${RERANK_POOL_COMFORT_GAIN:-0.12}" \
    "++planner.token_planner.rerank_pool_rescue_comfort_max=${RERANK_POOL_COMFORT_MAX:-0.04}" \
    "++planner.token_planner.rerank_comfort_first=${RERANK_COMFORT_FIRST:-true}" \
    "++planner.token_planner.rerank_constrained=${RERANK_CONSTRAINED:-false}" \
    "++planner.token_planner.rerank_max_route_penalty=${RERANK_MAX_ROUTE:-2.5}" \
    "++planner.token_planner.rerank_max_safety_penalty=${RERANK_MAX_SAFETY:-0.05}" \
    "++planner.token_planner.rerank_max_smooth_penalty=${RERANK_MAX_SMOOTH:-2.5}" \
    "++planner.token_planner.sanitize_trajectory=${SANITIZE_TRAJ:-false}" \
    "++planner.token_planner.sanitize_xy_blend=${SANITIZE_XY_BLEND:-0.25}" \
    "++planner.token_planner.sanitize_speed_blend=${SANITIZE_SPEED_BLEND:-0.25}" \
    "++planner.token_planner.sanitize_max_speed=${SANITIZE_MAX_SPEED:-14.0}" \
    "++planner.token_planner.sanitize_max_accel=${SANITIZE_MAX_ACCEL:-5.0}" \
    "++planner.token_planner.sanitize_max_decel=${SANITIZE_MAX_DECEL:-6.0}" \
    "++planner.token_planner.sanitize_max_yaw_rate=${SANITIZE_MAX_YAW_RATE:-0.8}" \
    scenario_builder="$SCENARIO_BUILDER" \
    scenario_filter="$SPLIT" \
    experiment_uid="$EXP_UID" \
    verbose="${SIM_VERBOSE:-false}" \
    worker="${SIM_WORKER:-ray_distributed}" \
    worker.threads_per_node="${THREADS_PER_NODE:-48}" \
    distributed_mode='SINGLE_NODE' \
    number_of_gpus_allocated_per_simulation="${GPU_PER_SIM:-0.2}" \
    enable_simulation_progress_bar="${SIM_PROGRESS_BAR:-false}" \
    "hydra.searchpath=[file://$TASK5_CFG_DIR, pkg://diffusion_planner.config.scenario_filter, pkg://diffusion_planner.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]"
