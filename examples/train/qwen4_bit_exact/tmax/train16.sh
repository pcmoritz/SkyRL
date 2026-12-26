#!/usr/bin/env bash
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
export AUDIT_DIR="$RUN_DIR"
export TMAX_GRADIENT_CHECK=1
# The distributed checkpoint writers share the cluster storage mount.
export SKYRL_WORKER_NCCL_TIMEOUT_IN_S="${SKYRL_WORKER_NCCL_TIMEOUT_IN_S:-2400}"
export TASK_FILE="$RUN_DIR/train_tasks.json"
export VLLM_ENGINE_READY_TIMEOUT_S=1800 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_BATCH_INVARIANT=1 FLA_TILELANG=0 NVTE_FLASH_ATTN=1 UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=4 UV_CONCURRENT_DOWNLOADS=12 MAX_JOBS=12
export PYTHONUNBUFFERED=1
export MODEL_PATH="${TMAX_INITIAL_WEIGHTS:-/mnt/cluster_storage/models/Qwen4-35B-A3B}"
[[ "$TMAX_ARTIFACTS" == s3://* ]]
resume=(trainer.resume_mode=null trainer.eval_before_train=true)
if [[ "${TMAX_FIRST_FROZEN:-0}" = 1 ]];then
    test -s "$RUN_DIR/eval/tblite/00000/summary.json"
    resume=(trainer.resume_mode=null trainer.eval_before_train=false)
fi
if [[ -n "${TMAX_RESUME:-}" && -z "${TMAX_FINAL_BENCH:-}" ]]; then
    resume=(trainer.resume_mode=from_path trainer.resume_path="$TMAX_RESUME" trainer.eval_before_train=false)
fi
export UV_LINK_MODE=hardlink
export RAY_ADDRESS=local
unset RAY_JOB_CONFIG_JSON_ENV_VAR RAY_RUNTIME_ENV_HOOK RAY_JOB_ID RAY_RAYLET_PID RAY_NAMESPACE
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_TMPDIR="/tmp/$TMAX_EXPERIMENT-ray"
export RAY_enable_ray_event=0 RAY_enable_core_worker_ray_event_to_aggregator=0
export RAY_worker_register_timeout_seconds=600 RAY_USAGE_STATS_ENABLED=0
export RAY_DEDUP_LOGS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SKYRL_DUMP_INFRA_LOG_TO_STDOUT=1 RAY_BACKEND_LOG_LEVEL=error
export CUDA_HOME=$W/cuda-13
for lib in cublasLt cublas; do
  test -e "$CUDA_HOME/lib/lib$lib.so" || ln -s "lib$lib.so.13" "$CUDA_HOME/lib/lib$lib.so"
done
export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
if [[ -d "$W/restore/images" ]]; then export TMAX_RESTORE="$W/restore"; fi
export PATH="$CUDA_HOME/bin:$PATH"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include/cccl${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export TORCH_EXTENSIONS_DIR="$W/extensions13"
export TORCH_CUDA_ARCH_LIST=10.0
export TOKENIZERS_PARALLELISM=false
mkdir -p "$RAY_TMPDIR"
test -s "$HERE/wide_train.py"
echo "Starting full Tmax on Qwen4 on $(hostname), PR $PR, UTC $(date -u)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv
uv run --isolated --frozen --project "$P" --extra dev --python 3.12 "$HERE/stable_qsa.py" -m wide_train \
  'data.val_data=[]' data.train_data="['$TASK_FILE']" data.dataloader.num_workers=0 data.dataloader.persistent_workers=false \
  trainer.strategy=megatron trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true generator.inference_engine.language_model_only=true \
  trainer.placement.colocate_all=true trainer.placement.policy_num_nodes=1 trainer.placement.policy_num_gpus_per_node=8 \
  trainer.policy.megatron_config.tensor_model_parallel_size=1 trainer.policy.megatron_config.pipeline_model_parallel_size=1 \
  trainer.policy.megatron_config.expert_model_parallel_size=8 trainer.policy.megatron_config.expert_tensor_parallel_size=1 \
  trainer.policy.megatron_config.context_parallel_size=1 trainer.policy.megatron_config.mtp_num_layers=0 \
  trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32=false trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers=2 \
  trainer.remove_microbatch_padding=true trainer.fused_lm_head_logprob=true \
  trainer.fused_lm_head_logprob_backend=vllm_bit_exact trainer.max_tokens_per_microbatch=8192 trainer.balance_dp_tokens=true \
  trainer.micro_forward_batch_size_per_gpu=1 trainer.micro_train_batch_size_per_gpu=1 \
  trainer.train_batch_size=8 trainer.policy_mini_batch_size=8 trainer.max_prompt_length=2048 \
  trainer.algorithm.check_logprobs_mismatch=true trainer.algorithm.enable_score_centering=false \
  trainer.algorithm.zero_variance_filter=true trainer.algorithm.advantage_estimator=grpo trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.policy_loss_type=dppo_capped trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.dppo.delta_low=0.1 trainer.algorithm.dppo.delta_high=0.1 trainer.algorithm.use_kl_loss=false \
  trainer.policy.model.lora.rank=0 trainer.policy.optimizer_config.lr=1e-6 trainer.policy.optimizer_config.max_grad_norm=1.0 trainer.policy.optimizer_config.weight_decay=0 \
  trainer.epochs=32 trainer.max_training_steps=500 trainer.algorithm.max_seq_len=67584 trainer.seed=42 trainer.update_epochs_per_batch=1 "${resume[@]}" \
  trainer.ckpt_interval=8 trainer.max_ckpts_to_keep=2 trainer.hf_save_interval=-1 trainer.eval_interval=25 \
  trainer.ckpt_path="$RUN_DIR/checkpoints10" trainer.export_path="$W/exports_wide01" trainer.log_path="$RUN_DIR/logs" \
  trainer.logger=console trainer.project_name=tmax trainer.run_name=tmax-q4-wide01 trainer.print_example_interval=-1 trainer.num_logger_train_samples=0 \
  generator.inference_engine.backend=vllm generator.inference_engine.num_engines=8 \
  generator.inference_engine.tensor_parallel_size=1 generator.inference_engine.max_num_seqs=32 generator.inference_engine.enforce_eager=false generator.inference_engine.distributed_executor_backend=mp \
  generator.inference_engine.gpu_memory_utilization=0.68 generator.inference_engine.enable_prefix_caching=true \
  generator.inference_engine.weight_sync_backend=nccl generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.enable_ray_prometheus_stats=false \
  'generator.inference_engine.engine_init_kwargs={"max_model_len":67584,"async_scheduling":false,"compilation_config":{"cudagraph_mode":"FULL_DECODE_ONLY"},"kv_cache_dtype":"nvfp4","attention_config":{"indexer_kv_dtype":"fp8"}}' \
  generator.sampling_params.temperature=1.0 generator.sampling_params.top_k=-1 generator.sampling_params.top_p=1.0 \
  generator.sampling_params.logprobs=1 generator.sampling_params.additional_kwargs.min_tokens=0 \
  generator.sampling_params.max_generate_length=65536 generator.n_samples_per_prompt=32 \
  generator.batched=false generator.apply_overlong_filtering=false
