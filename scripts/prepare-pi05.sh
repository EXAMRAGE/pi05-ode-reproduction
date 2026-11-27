set -euo pipefail
cd /home/intern/YufeiXin
export PATH="/home/intern/.local/bin:$PATH" UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/tools/uv-python" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/pi05-hf" HF_LEROBOT_HOME="$PWD/cache/pi05-lerobot" OPENPI_DATA_HOME="$PWD/cache/openpi" TMPDIR="$PWD/tmp" GIT_LFS_SKIP_SMUDGE=1
cd ODE-POLICY-pi05
cd vla/pi05_ode/openpi
uv run python -c 'from lerobot.common.datasets.lerobot_dataset import LeRobotDataset; d=LeRobotDataset("physical-intelligence/libero"); print("frames", len(d))'
uv run ../prepare_ode_data.py
echo PI05_DATA_READY
