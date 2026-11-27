set -euo pipefail
cd /home/intern/YufeiXin
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
    echo "$(date -Is) waiting for GPU"
    sleep 60
done
bash resume-pi05-vision-e1.sh >> logs/pi05-lora16-vision-e1-train.log 2>&1
bash eval-pi05-lora16-vision-e1.sh > logs/pi05-lora16-vision-e1-eval.log 2>&1
