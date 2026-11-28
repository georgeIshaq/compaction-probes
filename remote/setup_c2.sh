# Environment and one model on a Lambda GH200 (aarch64) box, reusing the system torch.
#   bash setup_c2.sh <hf model id> <local dir under ~/work>
set -ex
mkdir -p ~/work && cd ~/work
python3 -m venv --system-site-packages venv
. venv/bin/activate
pip install -q --upgrade pip
pip install -q -U transformers huggingface_hub safetensors accelerate hf_transfer jinja2 pillow sentencepiece protobuf
python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
HF_HUB_ENABLE_HF_TRANSFER=1 hf download "$1" --local-dir "$2"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo SETUP_C2_DONE
