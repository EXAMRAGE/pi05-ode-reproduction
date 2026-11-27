set -euo pipefail
cd /home/intern/YufeiXin
export PATH="/home/intern/.local/bin:$PATH" UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/tools/uv-python" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/pi05-hf" HF_LEROBOT_HOME="$PWD/cache/pi05-lerobot" OPENPI_DATA_HOME="$PWD/cache/openpi" TMPDIR="$PWD/tmp" GIT_LFS_SKIP_SMUDGE=1
cd ODE-POLICY-pi05
cd vla/pi05_ode/openpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled JAX_COMPILATION_CACHE_DIR=/home/intern/YufeiXin/cache/jax
export ODE_MID_EVAL_SCRIPT=/home/intern/YufeiXin/run-pi05-lora16-vision-half.sh
uv run scripts/train.py pi05_libero_ode_vlmquery_h8_lora16_vision --exp-name=lora16-vision-b4-seed42-e1 --batch-size=4 --fsdp-devices=1 --num-workers=2 --seed=42 --num-train-epochs=10 --stop-after-epoch=1 --lr-schedule.warmup-steps=9602 --lr-schedule.decay-steps=683660 --no-wandb-enabled
echo LORA16_E1_TRAIN_COMPLETE
