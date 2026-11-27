set -euo pipefail
cd /home/intern/YufeiXin
export PATH="/home/intern/.local/bin:$PATH" UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/tools/uv-python" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/pi05-hf" HF_LEROBOT_HOME="$PWD/cache/pi05-lerobot" OPENPI_DATA_HOME="$PWD/cache/openpi" TMPDIR="$PWD/tmp" GIT_LFS_SKIP_SMUDGE=1
cd ODE-POLICY-pi05
cd vla/pi05_ode/openpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled JAX_COMPILATION_CACHE_DIR=/home/intern/YufeiXin/cache/jax
root=/home/intern/YufeiXin
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
    echo "$(date -Is) waiting for GPU compute processes to finish"
    sleep 60
done
uv run scripts/train.py pi05_libero_ode_vlmquery_h8_lora16_vision --exp-name=smoke-lora-vision-b4-recheck --fsdp-devices=1 --batch-size=4 --num-train-epochs=None --num-train-steps=20 --log-interval=1 --num-workers=2 --no-save-checkpoints --no-wandb-enabled > "$root/logs/pi05-lora-vision-b4-recheck.log" 2>&1
cd "$root"
bash train-pi05-lora16-vision-e1.sh > logs/pi05-lora16-vision-e1-train.log 2>&1
bash eval-pi05-lora16-vision-e1.sh > logs/pi05-lora16-vision-e1-eval.log 2>&1
