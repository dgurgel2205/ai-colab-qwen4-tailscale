# AI Colab Qwen4 Tailscale

Script Python para executar o modelo **Qwen4-35B-A3B Abliterated** (`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`) em uma GPU **NVIDIA L4** no Google Colab usando `llama.cpp` (`llama-server`), com cache no Google Drive, exposição segura via **Tailscale** e acesso **OpenSSH** configurado automaticamente.

## O que o script faz

1. **Verificação de GPU e Google Drive**: valida a GPU disponível via `nvidia-smi` e garante que `/content/drive/MyDrive` esteja montado.
2. **Download e cache no Google Drive**: verifica se os arquivos GGUF já existem em `MODEL_DIR`; caso contrário, baixa do Hugging Face com `hf_transfer` habilitado.
3. **Compilação do `llama.cpp`**: clona e compila o `llama-server` com suporte CUDA para arquitetura L4 (`sm_89`).
4. **Execução do `llama-server`**: inicia o servidor OpenAI-compatible localmente em `127.0.0.1:8000` com Flash Attention (`-fa on`), KV cache quantizado (`q8_0`) e suporte a Jinja (`--jinja`).
5. **Rede Tailscale**: instala (se necessário) e inicia `tailscaled` em modo `userspace-networking`, autentica o nó e expõe a API via `tailscale serve`.
6. **OpenSSH Server**: instala e configura `openssh-server` com usuário dedicado e `sudo` sem senha (`NOPASSWD`), pronto para conexão via IP Tailscale ou MagicDNS.
7. **Configuração para OpenCode**: imprime no terminal o JSON pronto para uso no `opencode.json`.

## Pré-requisitos

- Google Colab com runtime **GPU L4** (ou compatível).
- Google Drive montado em `/content/drive` (no Colab CLI, execute antes: `colab drivemount -s qwen4`).
- Conta no [Tailscale](https://tailscale.com/) (opcionalmente uma `TAILSCALE_AUTH_KEY` para login automático sem interação).

## Variáveis de ambiente

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `QWEN4_QUANT` | `UD-IQ4_XS` | Quantização GGUF a baixar/executar (ex.: `UD-IQ3_XXS` para contexto `32k+`). |
| `QWEN4_CTX` | `16384` | Tamanho da janela de contexto (`-c`). |
| `QWEN4_N_CPU_MOE` | `0` | Camadas MoE enviadas à CPU (`-ncmoe`). Tente `4` ou `8` em caso de OOM. |
| `MODEL_DIR` | `/content/drive/MyDrive/LLM_Models/qwen4-35b-a3b-abliterated/<QUANT>` | Diretório no Drive para armazenar o modelo. |
| `TAILSCALE_HOSTNAME` | `colab-qwen4` | Hostname do nó na sua tailnet. |
| `TAILSCALE_AUTH_KEY` | `""` | Chave de autenticação Tailscale (se vazia, exibe o link de login no output). |
| `SSH_USER` | `your-user` | Usuário criado para acesso SSH. |
| `SSH_PASSWORD` | `your-password` | Senha do usuário SSH. |
| `SSH_PORT` | `22` | Porta do servidor OpenSSH. |

## Como usar

No Google Colab (notebook ou Colab CLI):

```bash
export TAILSCALE_AUTH_KEY="tskey-auth-..."
export SSH_USER="meu-usuario"
export SSH_PASSWORD="minha-senha-segura"

python3 run_qwen4_tailscale.py
```

Ao finalizar a inicialização, o script exibirá:
- A URL da API via Tailscale (`https://<magicdns>/v1` ou `http://<ip-tailscale>:8000/v1`);
- Os comandos `ssh` para acesso remoto pela rede Tailscale;
- O bloco JSON de configuração para o `opencode.json` usando `@ai-sdk/openai-compatible`.

## Logs no Colab

- `llama-server`: `/tmp/llama_server.log`
- `tailscaled`: `/tmp/tailscaled.log`
- `sshd`: `/tmp/sshd.log`
