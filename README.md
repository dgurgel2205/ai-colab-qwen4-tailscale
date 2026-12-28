# AI Colab Qwen4 Tailscale

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab" />
  <img src="https://img.shields.io/badge/NVIDIA_L4-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA L4" />
  <img src="https://img.shields.io/badge/llama.cpp-000000?style=for-the-badge&logo=cplusplus&logoColor=white" alt="llama.cpp" />
  <img src="https://img.shields.io/badge/Tailscale-242424?style=for-the-badge&logo=tailscale&logoColor=white" alt="Tailscale" />
  <img src="https://img.shields.io/badge/OpenSSH-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white" alt="OpenSSH" />
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face" />
</p>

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
colab new -s qwen4 --gpu L4
colab drivemount -s qwen4
colab exec -s qwen4 --timeout 0 --env TAILSCALE_AUTH_KEY="tskey-auth-key" -f "h:\My Driver\Colab Notebooks\run_qwen4_tailscale.py"
```

Once initialized, the script prints:
- `ssh` commands for remote access over Tailscale;
- The `opencode.json` configuration block using `@ai-sdk/openai-compatible`.

## Colab logs

- `llama-server`: `/tmp/llama_server.log`
- `tailscaled`: `/tmp/tailscaled.log`
- `sshd`: `/tmp/sshd.log`
