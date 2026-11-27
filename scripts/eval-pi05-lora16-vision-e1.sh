set -euo pipefail
cd /home/intern/YufeiXin
export PATH="/home/intern/.local/bin:$PATH" UV_CACHE_DIR="$PWD/cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/tools/uv-python" XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/pi05-hf" HF_LEROBOT_HOME="$PWD/cache/pi05-lerobot" OPENPI_DATA_HOME="$PWD/cache/openpi" TMPDIR="$PWD/tmp" GIT_LFS_SKIP_SMUDGE=1
cd ODE-POLICY-pi05
cd vla/pi05_ode/openpi
root=/home/intern/YufeiXin
client="$root/envs/ode/bin/python"
export PIP_CACHE_DIR="$root/cache/pip"
export PYTHONPATH="$root/envs/pi05-eval-extra:$PWD/packages/openpi-client/src:$PWD/src"
export LIBERO_CONFIG_PATH="$root/ODE-POLICY/third_party/libero_config" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
"$client" examples/libero/main.py --help > "$root/logs/pi05-eval-client-help.log"
grep -qx LORA16_E1_TRAIN_COMPLETE "$root/logs/pi05-lora16-vision-e1-train.log"
run=pi05_libero_ode_vlmquery_h8_lora16_vision
ckpt="$PWD/../checkpoints/$run/lora16-vision-b4-seed42-e1/68366"
test -d "$ckpt/params"
out="$root/results/pi05-lora16-vision-b4-e1"
mkdir -p "$out"
port=18788
env -u PYTHONPATH XLA_PYTHON_CLIENT_PREALLOCATE=false uv run scripts/serve_policy.py --port "$port" policy:checkpoint --policy.config="$run" --policy.dir="$ckpt" > "$root/logs/pi05-lora16-vision-e1-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for attempt in $(seq 1 120); do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then break; fi
  kill -0 "$server"
  sleep 5
done
for suite in libero_spatial libero_object libero_goal libero_10; do
  "$client" examples/libero/main.py --args.host 127.0.0.1 --args.port "$port" --args.task-suite-name "$suite" --args.num-trials-per-task 10 --args.seed 42 --args.use-ode --args.replan-steps 8 --args.result-out-path "$out/$suite.json"
done
"$client" - "$out" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
total = 0
lines = []
for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
    result = json.loads((root / f"{suite}.json").read_text())
    assert result["episodes"] == 100, result["episodes"]
    wins = result["successes"]
    total += wins
    lines.append(f"{suite}: {wins}/100 = {wins:.1f}%")
mean = total / 4
lines.append(f"Mean: {total}/400 = {mean:.2f}%")
lines.append(f"Difference vs 96.0%: {mean-96:+.2f} percentage points")
report = "\n".join(lines) + "\n"
(root / "summary.txt").write_text(report)
print(report, end="")
PY
echo LORA16_E1_EVAL_COMPLETE
