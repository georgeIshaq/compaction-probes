# Environment, sandbox tools and one model on a Lambda H100 (x86) or GH200 (aarch64) box, for compact_v3.py.
#   bash setup_c3.sh <hf model id> <local dir under ~/work>
set -ex
mkdir -p ~/work && cd ~/work
python3 -m venv --system-site-packages venv
. venv/bin/activate
pip install -q --upgrade pip
pip install -q -U transformers huggingface_hub safetensors accelerate hf_transfer jinja2 pillow sentencepiece protobuf pytest
if [ "$(uname -m)" = x86_64 ]; then
  pip install -q "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url https://download.pytorch.org/whl/cu128
fi
python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
sudo apt-get install -y -q bubblewrap >/dev/null 2>&1 || true
sudo mkdir -p /repo
mkdir -p /dev/shm/c3
bwrap --ro-bind / / --bind /dev/shm/c3 /repo --unshare-net --chdir /repo pwd || echo BWRAP_UNAVAILABLE
HF_HUB_ENABLE_HF_TRANSFER=1 hf download "$1" --local-dir "$2"
nvidia-smi --query-gpu=name,memory.total --format=csv
nproc; free -g | head -2; df -h /dev/shm ~ | tail -2
echo SETUP_C3_DONE
