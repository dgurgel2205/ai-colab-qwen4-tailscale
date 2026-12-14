"""Executa Qwen4-35B-A3B Abliterated (UD-IQ4_XS) na GPU L4 via llama-server e expõe via Tailscale."""

import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

# === CONFIGURAÇÕES ===
REPO_ID = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"
QUANT = os.environ.get("QWEN4_QUANT", "UD-IQ4_XS")  # ou "UD-IQ3_XXS" para contexto 32k+
MODEL_ALIAS = "qwen4-35b-a3b-abliterated"
API_PORT = 8000
CTX_SIZE = int(os.environ.get("QWEN4_CTX", "16384"))
N_CPU_MOE = int(os.environ.get("QWEN4_N_CPU_MOE", "0"))  # tente 4 ou 8 se der OOM
MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    f"/content/drive/MyDrive/LLM_Models/{MODEL_ALIAS}/{QUANT}",
)

TAILSCALE_HOSTNAME = os.environ.get("TAILSCALE_HOSTNAME", "colab-qwen4")
TAILSCALE_AUTH_KEY = os.environ.get("TAILSCALE_AUTH_KEY", "")

SSH_USER = os.environ.get("SSH_USER", "your-user")
SSH_PASSWORD = os.environ.get("SSH_PASSWORD", "your-password")
SSH_PORT = int(os.environ.get("SSH_PORT", "22"))


def run(cmd, **kwargs):
    print("+", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    return subprocess.run(cmd, check=True, **kwargs)


def ensure_drive_mounted(mount_point: str = "/content/drive"):
    """Garante que o Google Drive está montado antes de verificar/baixar o modelo."""
    if os.path.isdir(f"{mount_point}/MyDrive"):
        return
    try:
        from google.colab import drive
        drive.mount(mount_point)
    except Exception as exc:
        raise RuntimeError(
            f"Google Drive não está montado em {mount_point}. "
            "No Colab CLI, execute antes: colab drivemount -s qwen4"
        ) from exc
    if not os.path.isdir(f"{mount_point}/MyDrive"):
        raise RuntimeError(
            f"Google Drive não encontrado em {mount_point}/MyDrive. "
            "No Colab CLI, execute antes: colab drivemount -s qwen4"
        )


def ensure_model_in_drive() -> str:
    """Verifica se os GGUFs já estão no Drive; se não estiverem, faz o download."""
    gguf_dir = f"{MODEL_DIR}/unsloth/{QUANT}"
    part1 = sorted(glob.glob(f"{gguf_dir}/*-00001-of-*.gguf"))
    part2 = sorted(glob.glob(f"{gguf_dir}/*-00002-of-*.gguf"))

    if part1 and part2 and all(os.path.getsize(p) > 1024**3 for p in (part1[0], part2[0])):
        print(f"Modelo já encontrado no Google Drive (pulando download): {part1[0]}", flush=True)
        return part1[0]

    print(f"Modelo não encontrado em {gguf_dir}. Baixando para o Google Drive...", flush=True)
    run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "hf_transfer"])
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download

    os.makedirs(MODEL_DIR, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=MODEL_DIR,
        allow_patterns=[f"unsloth/{QUANT}/*.gguf"],
    )
    part1 = sorted(glob.glob(f"{gguf_dir}/*-00001-of-*.gguf"))
    if not part1:
        raise FileNotFoundError(f"Arquivo GGUF não encontrado em {gguf_dir}")
    print(f"Download concluído no Drive: {part1[0]}", flush=True)
    return part1[0]


def setup_openssh(user: str, password: str, port: int = 22):
    """Instala, configura e valida o openssh-server na porta especificada."""
    print(f"\n=== Configurando OpenSSH Server (usuário: {user}, porta: {port}) ===")
    env = {**os.environ, "DEBIAN_FRONTEND": "noninteractive"}
    if not os.path.exists("/usr/sbin/sshd"):
        run(["apt-get", "update", "-qq"], env=env)
        run(["apt-get", "install", "-y", "-qq", "openssh-server", "sudo"], env=env)

    if subprocess.run(["id", user], capture_output=True).returncode != 0:
        run(["useradd", "-m", "-s", "/bin/bash", user])

    subprocess.run(["chpasswd"], input=f"{user}:{password}\n", text=True, check=True)
    run(["usermod", "-aG", "sudo", user])

    sudoers_file = f"/etc/sudoers.d/{user}"
    with open(sudoers_file, "w", encoding="utf-8") as sf:
        sf.write(f"{user} ALL=(ALL) NOPASSWD:ALL\n")
    os.chmod(sudoers_file, 0o440)

    sshd_main_cfg = "/etc/ssh/sshd_config"
    if os.path.exists(sshd_main_cfg):
        with open(sshd_main_cfg, "r", encoding="utf-8") as mf:
            cfg_text = mf.read()
        if "sshd_config.d/*.conf" not in cfg_text:
            with open(sshd_main_cfg, "w", encoding="utf-8") as mf:
                mf.write("Include /etc/ssh/sshd_config.d/*.conf\n" + cfg_text)

    os.makedirs("/etc/ssh/sshd_config.d", exist_ok=True)
    with open("/etc/ssh/sshd_config.d/00-colab-ssh.conf", "w", encoding="utf-8") as cf:
        cf.write(
            f"Port {port}\n"
            "AddressFamily inet\n"
            "ListenAddress 0.0.0.0\n"
            "PasswordAuthentication yes\n"
            "KbdInteractiveAuthentication yes\n"
            "PubkeyAuthentication yes\n"
            "PermitRootLogin yes\n"
            "UsePAM yes\n"
        )

    os.makedirs("/run/sshd", exist_ok=True)
    os.makedirs("/var/run/sshd", exist_ok=True)
    run(["ssh-keygen", "-A"])
    run(["/usr/sbin/sshd", "-t"])

    subprocess.run(["pkill", "-x", "sshd"], check=False)
    time.sleep(0.5)
    run(["/usr/sbin/sshd", "-E", "/tmp/sshd.log"])

    # Valida que a porta SSH realmente abriu em 127.0.0.1:port
    for _ in range(10):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                print(f"OpenSSH validado e escutando em 0.0.0.0:{port} para '{user}' (sudo NOPASSWD).", flush=True)
                return
        except OSError:
            time.sleep(0.5)

    sshd_err = ""
    if os.path.exists("/tmp/sshd.log"):
        with open("/tmp/sshd.log", "r", encoding="utf-8", errors="replace") as lf:
            sshd_err = lf.read()
    raise RuntimeError(f"OpenSSH não abriu a porta {port}. Log (/tmp/sshd.log):\n{sshd_err}")


def main():
    print("=== 1. Verificando GPU e Google Drive ===")
    run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"])
    ensure_drive_mounted("/content/drive")

    print("\n=== 2. Verificando/baixando modelo GGUF no Google Drive ===")
    model_path = ensure_model_in_drive()

    print("\n=== 3. Compilando llama.cpp para L4 (sm_89) ===")
    llama_bin = "/content/llama.cpp/build/bin/llama-server"
    if not os.path.exists(llama_bin):
        if not os.path.exists("/content/llama.cpp"):
            run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", "/content/llama.cpp"])
        run([
            "cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build",
            "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=89", "-DLLAMA_CURL=OFF",
        ])
        nproc = str(os.cpu_count() or 4)
        run([
            "cmake", "--build", "/content/llama.cpp/build",
            "--config", "Release", "--target", "llama-server", f"-j{nproc}",
        ])

    print("\n=== 4. Iniciando llama-server ===")
    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    time.sleep(1)

    help_out = subprocess.check_output([llama_bin, "--help"], text=True, stderr=subprocess.STDOUT)
    cmd = [
        llama_bin,
        "-m", model_path,
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(API_PORT),
        "-ngl", "99",
        "-ot", "per_layer_token_embd=CPU",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", str(CTX_SIZE),
        "--jinja",
    ]
    if N_CPU_MOE > 0 and "-ncmoe" in help_out:
        cmd.extend(["-ncmoe", str(N_CPU_MOE)])
    if "--load-mode" in help_out:
        cmd.extend(["--load-mode", "mmap"])
    if "--lazy-mode" in help_out:
        cmd.extend(["--lazy-mode", "on"])

    print("Iniciando:", " ".join(cmd), flush=True)
    log_file = open("/tmp/llama_server.log", "w")
    server_proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    for _ in range(180):
        if server_proc.poll() is not None:
            with open("/tmp/llama_server.log", "r") as lf:
                print(lf.read()[-4000:])
            raise RuntimeError("llama-server encerrou inesperadamente.")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{API_PORT}/v1/models", timeout=2) as resp:
                if resp.status == 200:
                    print("Servidor pronto:", resp.read().decode(), flush=True)
                    break
        except Exception:
            time.sleep(3)
    else:
        raise TimeoutError("Tempo esgotado aguardando llama-server iniciar.")

    print("\n=== 5. Conectando Tailscale e expondo API ===")
    if shutil.which("tailscale") is None:
        run(["bash", "-c", "curl -fsSL https://tailscale.com/install.sh | sh"])

    subprocess.run(["pkill", "-f", "tailscaled"], check=False)
    time.sleep(1)
    os.makedirs("/tmp/tailscale", exist_ok=True)
    sock = "/tmp/tailscale/tailscaled.sock"

    ts_log = open("/tmp/tailscaled.log", "w")
    subprocess.Popen(
        ["tailscaled", "--tun=userspace-networking", "--statedir=/tmp/tailscale", f"--socket={sock}"],
        stdout=ts_log, stderr=subprocess.STDOUT,
    )
    for _ in range(20):
        if os.path.exists(sock):
            break
        time.sleep(0.5)

    up_cmd = ["tailscale", f"--socket={sock}", "up", f"--hostname={TAILSCALE_HOSTNAME}"]
    if TAILSCALE_AUTH_KEY:
        up_cmd.append(f"--auth-key={TAILSCALE_AUTH_KEY}")
    else:
        print("Sem TAILSCALE_AUTH_KEY; abra o link abaixo para autenticar:", flush=True)
    run(up_cmd)

    serve_res = subprocess.run(
        ["tailscale", f"--socket={sock}", "serve", "--bg", str(API_PORT)],
        capture_output=True, text=True,
    )
    status = json.loads(subprocess.check_output(["tailscale", f"--socket={sock}", "status", "--json"], text=True))
    dns_name = (status.get("Self", {}).get("DNSName") or "").rstrip(".")
    ts_ips = status.get("TailscaleIPs") or []
    ts_ip = next((ip for ip in ts_ips if "." in ip), ts_ips[0] if ts_ips else "")

    setup_openssh(SSH_USER, SSH_PASSWORD, SSH_PORT)

    base_url = f"https://{dns_name}/v1" if (serve_res.returncode == 0 and dns_name) else f"http://{ts_ip}:{API_PORT}/v1"
    print(f"\nTÚNEL TAILSCALE ATIVO: {base_url}")
    if ts_ip:
        print(f"IP Tailscale direto: http://{ts_ip}:{API_PORT}/v1")
        print(f"SSH via Tailscale:   ssh {SSH_USER}@{ts_ip} -p {SSH_PORT}")
    if dns_name:
        print(f"SSH via MagicDNS:    ssh {SSH_USER}@{dns_name} -p {SSH_PORT}")

    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "colab-tailscale": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Colab L4 (Tailscale)",
                "options": {"baseURL": base_url, "apiKey": "colab-local"},
                "models": {MODEL_ALIAS: {"name": "Qwen4-35B-A3B Abliterated (Colab L4)"}},
            }
        },
        "model": f"colab-tailscale/{MODEL_ALIAS}",
    }
    print("\nopencode.json:")
    print(json.dumps(cfg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
