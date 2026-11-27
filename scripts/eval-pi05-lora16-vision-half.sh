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
run=pi05_libero_ode_vlmquery_h8_lora16_vision
ckpt="$PWD/../checkpoints/$run/lora16-vision-b4-seed42-e1/34183"
test -d "$ckpt/params"
out="$root/results/pi05-lora16-vision-b4-half"
mkdir -p "$out"
port=18789
env -u PYTHONPATH XLA_PYTHON_CLIENT_PREALLOCATE=false uv run scripts/serve_policy.py --port "$port" policy:checkpoint --policy.config="$run" --policy.dir="$ckpt" > "$root/logs/pi05-lora16-vision-half-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for attempt in $(seq 1 120); do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then break; fi
  kill -0 "$server"
  sleep 5
done
for suite in libero_spatial libero_object libero_goal libero_10; do
  "$client" examples/libero/main.py --args.host 127.0.0.1 --args.port "$port" --args.task-suite-name "$suite" --args.num-trials-per-task 2 --args.seed 42 --args.use-ode --args.replan-steps 8 --args.result-out-path "$out/$suite.json"
done
 "$client" - "$out" <<'EOF_SUMMARY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
baseline = out.parent / "pi05-frozen-b4-e1"
lines = []
wins = old_wins = gains = losses = 0
for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
    rows = json.loads((out / f"{suite}.json").read_text())["episode_records"]
    old = {(r["task_id"], r["init_id"]): r["success"] for r in map(json.loads, (baseline / f"{suite}.episodes.jsonl").open())}
    ids = {(r["task_id"], r["init_id"]) for r in rows}
    assert ids == {(task, init) for task in range(10) for init in range(2)}
    pairs = [(old[r["task_id"], r["init_id"]], r["success"]) for r in rows]
    a, b = sum(x for x, _ in pairs), sum(y for _, y in pairs)
    old_wins += a
    wins += b
    gains += sum(not x and y for x, y in pairs)
    losses += sum(x and not y for x, y in pairs)
    lines.append(f"{suite}: LoRA {b}/20, frozen {a}/20")
lines.append(f"Total: LoRA {wins}/80, frozen {old_wins}/80; {(wins-old_wins)*1.25:+.2f} pp; improved {gains}, regressed {losses}")
report = chr(10).join(lines) + chr(10)
(out / "summary.txt").write_text(report)
print(report)
EOF_SUMMARY
