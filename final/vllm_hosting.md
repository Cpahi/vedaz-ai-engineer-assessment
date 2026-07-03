# Hosting the fine-tuned Vedaz model on a VPS with vLLM

This write-up documents how to take the fine-tuned Qwen model from the training
notebook and serve it in production on a GPU VPS using vLLM, exposed as an
OpenAI-compatible API that the Vedaz app can call directly.

## Why vLLM

vLLM is a high-throughput inference server for LLMs. Two reasons it is the right
choice here:

1. **OpenAI-compatible API.** It serves `/v1/chat/completions` and
   `/v1/completions` in the exact shape the OpenAI SDK expects, so the existing
   Vedaz code (which already speaks the OpenAI API) points at it by changing one
   base URL. No client rewrite.
2. **Throughput.** PagedAttention and continuous batching let one GPU serve many
   concurrent chats efficiently, which is what an astrology chat product needs at
   scale.

## What you need

- A **GPU VPS** running Ubuntu 22.04 with an NVIDIA GPU. The fine-tuned
  Qwen2.5-1.5B fits comfortably on a single 16 GB card (T4, L4, A10, RTX A4000).
  A larger 7B model would want 24 GB or more.
- SSH access to the VPS.
- The **merged fine-tuned model** produced by the training notebook (LoRA adapter
  merged into the base weights). The notebook saves it and pushes it to the
  Hugging Face Hub, which is the cleanest way to move it onto the VPS.

## Step 1: Provision and access the VPS

Create a GPU instance (Ubuntu 22.04 LTS) on any GPU cloud, note its public IP,
and SSH in:

```bash
ssh root@YOUR_VPS_IP
```

## Step 2: Install the NVIDIA driver

vLLM needs a working GPU driver. Install it and confirm the GPU is visible:

```bash
sudo apt update && sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers autoinstall
sudo reboot
```

After the reboot, SSH back in and verify:

```bash
nvidia-smi
```

You should see the GPU listed. vLLM ships its own CUDA runtime through its pip
wheel, so you do not need to install the full CUDA toolkit separately.

## Step 3: Install vLLM

Use an isolated Python environment so nothing clashes with system packages:

```bash
sudo apt install -y python3-venv
python3 -m venv ~/vllm-env
source ~/vllm-env/bin/activate
pip install --upgrade pip
pip install vllm
```

## Step 4: Get the model onto the VPS

The training notebook merges the LoRA adapter into the base model and pushes the
result to the Hugging Face Hub (for example `Cpahi/vedaz-qwen`). On the
VPS, log in once so vLLM can pull it:

```bash
pip install huggingface_hub
huggingface-cli login   # paste a HF access token
```

If you would rather not use the Hub, copy the merged model folder up with `scp`:

```bash
scp -r ./vedaz-qwen-merged root@YOUR_VPS_IP:/root/vedaz-qwen-merged
```

Either the Hub repo id or the local folder path is the "model" you pass to vLLM
in the next step.

## Step 5: Serve the model

Start vLLM as an OpenAI-compatible server. Set an API key so the endpoint is not
open to the world:

```bash
vllm serve Cpahi/vedaz-qwen \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key "REPLACE_WITH_A_LONG_RANDOM_KEY" \
  --served-model-name vedaz-astrologer \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --dtype float16
```

Key flags:
- `--served-model-name` is the name clients pass as `model`.
- `--max-model-len` caps context length. 4096 is plenty for these chats and keeps
  memory use predictable.
- `--gpu-memory-utilization 0.90` lets vLLM use most of the card for the KV cache.
- `--dtype float16` for GPUs without native bf16 (T4). Use `bfloat16` on A100/L4.

Serving a base model plus the adapter without merging is also possible with
`--enable-lora` and `--lora-modules`, which is useful if you want to hot-swap
adapters. For a single production model, the merged version is simpler.

## Step 6: Test the endpoint

From your laptop, hit the OpenAI-compatible route with the system prompt the
model was trained on:

```bash
curl http://YOUR_VPS_IP:8000/v1/chat/completions \
  -H "Authorization: Bearer REPLACE_WITH_A_LONG_RANDOM_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "vedaz-astrologer",
    "messages": [
      {"role": "system", "content": "आप Vedaz के AI ज्योतिषी हैं..."},
      {"role": "user", "content": "Sade sati chal rahi hai, bahut dar lag raha hai."}
    ],
    "temperature": 0.7
  }'
```

Because it is OpenAI-compatible, the existing Vedaz Python code works with only
two changes, the base URL and the key:

```python
from openai import OpenAI
client = OpenAI(base_url="http://YOUR_VPS_IP:8000/v1", api_key="REPLACE_WITH_A_LONG_RANDOM_KEY")
resp = client.chat.completions.create(
    model="vedaz-astrologer",
    messages=[{"role": "user", "content": "..."}],
)
print(resp.choices[0].message.content)
```

## Step 7: Make it production-grade

**Run it as a service** so it survives reboots and restarts on failure. Create
`/etc/systemd/system/vllm.service`:

```ini
[Unit]
Description=vLLM Vedaz server
After=network.target

[Service]
User=root
ExecStart=/root/vllm-env/bin/vllm serve Cpahi/vedaz-qwen \
  --host 0.0.0.0 --port 8000 \
  --api-key REPLACE_WITH_A_LONG_RANDOM_KEY \
  --served-model-name vedaz-astrologer \
  --max-model-len 4096 --gpu-memory-utilization 0.90 --dtype float16
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now vllm
sudo journalctl -u vllm -f   # watch the logs
```

**Put a reverse proxy in front** (nginx) so you can serve over HTTPS on a domain
instead of exposing port 8000. Point a subdomain (for example
`api.vedaz.example`) at the VPS, then use nginx to proxy `443` to
`127.0.0.1:8000` and get a free TLS certificate with certbot:

```bash
sudo apt install -y nginx certbot python3-certbot-nginx
# add a proxy_pass to 127.0.0.1:8000 in the nginx server block, then:
sudo certbot --nginx -d api.vedaz.example
```

With nginx handling TLS, bind vLLM to `127.0.0.1` instead of `0.0.0.0` so it is
only reachable through the proxy.

**Lock down the firewall** so only SSH and HTTPS are open:

```bash
sudo ufw allow 22
sudo ufw allow 443
sudo ufw enable
```

## Scaling and cost notes

- **Bigger models:** for a 7B+ model across multiple GPUs, add
  `--tensor-parallel-size N`.
- **Cheaper serving:** quantized weights (AWQ or GPTQ) cut VRAM and cost with a
  small quality trade-off, served with `--quantization awq`.
- **Concurrency:** vLLM batches requests automatically, so a single 16 GB GPU
  handles many simultaneous chats. Watch `nvidia-smi` and the vLLM logs under
  load and raise `--max-model-len` or the GPU only if the KV cache is the limit.
- **Monitoring:** vLLM exposes Prometheus metrics at `/metrics` for latency and
  throughput dashboards.

## Summary

Provision a GPU VPS, install the NVIDIA driver and vLLM, pull the merged
fine-tuned model from the Hugging Face Hub, and run `vllm serve` with an API key.
That gives an OpenAI-compatible endpoint the Vedaz app can use by swapping one
base URL. Wrap it in a systemd service, an nginx TLS proxy, and a firewall, and
it is a stable production deployment.
