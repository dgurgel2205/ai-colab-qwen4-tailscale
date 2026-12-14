# AI Colab Qwen4 Tailscale

Python script to run the **Qwen4-35B-A3B Abliterated** model (`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`) on an **NVIDIA L4** GPU in Google Colab via `llama.cpp` (`llama-server`), with Google Drive caching, secure **Tailscale** exposure, and automated **OpenSSH** setup.

## What the script does

1. **GPU and Google Drive check**: verifies the available GPU via `nvidia-smi` and ensures `/content/drive/MyDrive` is mounted.
2. **Download and Google Drive cache**: checks if the GGUF files already exist in `MODEL_DIR`; otherwise downloads them from Hugging Face with `hf_transfer` enabled.
3. **`llama.cpp` build**: clones and compiles `llama-server` with CUDA support for the L4 architecture (`sm_89`).
4. **`llama-server` startup**: starts the OpenAI-compatible server locally on `127.0.0.1:8000` with Flash Attention (`-fa on`), quantized KV cache (`q8_0`), and Jinja support (`--jinja`).
5. **Tailscale networking**: installs (if needed) and starts `tailscaled` in `userspace-networking` mode, authenticates the node, and exposes the API via `tailscale serve`.
6. **OpenSSH Server**: installs and configures `openssh-server` with a dedicated user and passwordless `sudo` (`NOPASSWD`), ready for connection via Tailscale IP or MagicDNS.
7. **OpenCode configuration**: prints a ready-to-use JSON block for `opencode.json`.

## Prerequisites

- Google Colab with an **L4 GPU** runtime (or compatible).
- Google Drive mounted at `/content/drive` (in Colab CLI, run beforehand: `colab drivemount -s qwen4`).
- A [Tailscale](https://tailscale.com/) account (optionally a `TAILSCALE_AUTH_KEY` for non-interactive authentication).

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `QWEN4_QUANT` | `UD-IQ4_XS` | GGUF quantization to download/run (e.g. `UD-IQ3_XXS` for `32k+` context). |
| `QWEN4_CTX` | `16384` | Context window size (`-c`). |
| `QWEN4_N_CPU_MOE` | `0` | MoE layers offloaded to CPU (`-ncmoe`). Try `4` or `8` if OOM occurs. |
| `MODEL_DIR` | `/content/drive/MyDrive/LLM_Models/qwen4-35b-a3b-abliterated/<QUANT>` | Google Drive directory used to store the model. |
| `TAILSCALE_HOSTNAME` | `colab-qwen4` | Node hostname in your tailnet. |
| `TAILSCALE_AUTH_KEY` | `""` | Tailscale auth key (if empty, prints the interactive login URL). |
| `SSH_USER` | `your-user` | Username created for SSH access. |
| `SSH_PASSWORD` | `your-password` | Password for the SSH user. |
| `SSH_PORT` | `22` | OpenSSH server port. |

## Usage

In Google Colab (notebook or Colab CLI):

```bash
export TAILSCALE_AUTH_KEY="tskey-auth-..."
export SSH_USER="my-user"
export SSH_PASSWORD="my-strong-password"

python3 run_qwen4_tailscale.py
```

Once initialized, the script prints:
- The Tailscale API URL (`https://<magicdns>/v1` or `http://<tailscale-ip>:8000/v1`);
- `ssh` commands for remote access over Tailscale;
- The `opencode.json` configuration block using `@ai-sdk/openai-compatible`.

## Colab logs

- `llama-server`: `/tmp/llama_server.log`
- `tailscaled`: `/tmp/tailscaled.log`
- `sshd`: `/tmp/sshd.log`
