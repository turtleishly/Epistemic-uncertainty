# USE `modal run start_jupyter.py` to run
# Note: the printed URL may wrap in the terminal — copy it as one line.
#
# Storage layout (both are Modal Volumes, i.e. persistent network disks):
#   /root/cache    -> models-cache-vol        shared HF model cache, reused across ALL projects
#   /root/outputs  -> apart-epistemic-outputs this project's results; Jupyter starts here
# Anything written anywhere else in the container is lost when the sandbox stops.
#
# Code: local ./src is pushed to /root/project/src at startup and re-pushed
# whenever you save a file (while this script is running), so notebooks can
# `from src import ...` with %autoreload picking up your edits.

import modal
import modal.exception
import secrets
import time
from pathlib import Path

# CHANGE THESE SETTINGS TO SUIT YOUR PROJECT

PROJECT_OUTPUTS_VOLUME = "apart-epistemic-outputs"
# "L4" (24GB, bf16) is enough for Qwen3-1.7B. Use "A100-80GB" / "H100" for Qwen3-14B.
# Avoid "T4": no native bf16, and Qwen3 + lenses are bf16/fp32.
GPU = "L4"
MAX_LIFETIME_S = 3 * 3600  # hard cap no matter what
IDLE_TIMEOUT_S = 20 * 60  # shut down after this long with no connections/activity

requirements_path = Path(__file__).with_name("requirements.txt")
LOCAL_SRC = Path(__file__).with_name("src")
REMOTE_PROJECT = "/root/project"  # on PYTHONPATH; src/ is synced to {REMOTE_PROJECT}/src
SYNC_INTERVAL_S = 2
TUNNEL_WAIT_S = 10 * 60  # give up if Jupyter isn't reachable after this long

# Looks for .env starting from this script's directory
dotenv_secret = modal.Secret.from_dotenv(__file__)

models_vol = modal.Volume.from_name("models-cache-vol", create_if_missing=True)
outputs_vol = modal.Volume.from_name(PROJECT_OUTPUTS_VOLUME, create_if_missing=True)

my_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")  # jlens is installed from GitHub
    .uv_pip_install(requirements=[str(requirements_path)])
)

app = modal.App("custom-mech-interp", image=my_image)


@app.local_entrypoint()
def main():
    print(f"🚀 Spinning up your {GPU} environment...")

    token = secrets.token_urlsafe(16)

    sandbox = modal.Sandbox.create(
        # `python -m` rather than the bare `jupyter` entry point, which isn't
        # reliably on PATH in uv-built images ("jupyter: No such file or directory").
        "python", "-m", "jupyter", "lab",
        "--no-browser",
        "--ip=0.0.0.0",
        "--port=8888",
        "--allow-root",
        f"--ServerApp.token={token}",
        "--ServerApp.disable_check_xsrf=True",
        "--ServerApp.allow_origin='*'",
        app=app,
        image=my_image,  # required: Sandboxes do NOT inherit App(image=...); omitting this gives a bare image
        gpu=GPU,
        encrypted_ports=[8888],
        timeout=MAX_LIFETIME_S,
        idle_timeout=IDLE_TIMEOUT_S,
        workdir="/root/outputs",  # relative paths in notebooks land on the outputs volume
        volumes={
            "/root/cache": models_vol,
            "/root/outputs": outputs_vol,
        },
        env={
            "HF_HOME": "/root/cache",  # hub cache defaults to /root/cache/hub
            "OUTPUT_DIR": "/root/outputs",
            "PYTHONPATH": REMOTE_PROJECT,
        },
        secrets=[dotenv_secret],  # injects .env keys as env vars
    )

    try:
        tunnel_url = _wait_for_tunnel(sandbox, 8888)
        print("\n✅ SUCCESS! Your GPU Server is ready.")
        print("🔗 COPY THIS URL into VS Code 'Existing Jupyter Server':")
        print(f"{tunnel_url}/lab?token={token}\n")
        print(f"💾 Save results under /root/outputs (volume '{PROJECT_OUTPUTS_VOLUME}').")
        print("   Press Ctrl+C to stop the server.\n")
        _sync_loop(sandbox)
    except KeyboardInterrupt:
        print("Stopping server...")
    finally:
        # Always shut down (also on crashes) so the GPU stops billing
        # and volume writes get committed.
        sandbox.terminate()


def _wait_for_tunnel(sandbox, port: int) -> str:
    """Wait for the port to be exposed. GPU scheduling + pulling a big image can take
    several minutes, longer than Modal's 50s default for tunnels()."""
    start = time.time()
    while True:
        try:
            url = sandbox.tunnels(timeout=30)[port].url
            time.sleep(5)  # tunnels can exist before the process crashes; catch an instant exit
            if sandbox.poll() is None:
                return url
            print(sandbox.stdout.read()[-3000:], sandbox.stderr.read()[-3000:], sep="\n")
            raise RuntimeError(f"sandbox exited with code {sandbox.returncode} right after starting")
        except modal.exception.SandboxTimeoutError:
            if sandbox.poll() is not None:  # container exited: show why instead of waiting forever
                print(sandbox.stdout.read()[-3000:], sandbox.stderr.read()[-3000:], sep="\n")
                raise RuntimeError(f"sandbox exited with code {sandbox.returncode} before Jupyter came up")
            if time.time() - start > TUNNEL_WAIT_S:
                raise
            print(f"  ...still starting ({int(time.time() - start)}s, waiting for a {GPU} + Jupyter)")


def _sync_loop(sandbox):
    """Push local src/*.py into the sandbox now and on every save, until it exits."""
    mtimes: dict[Path, float] = {}
    first = True
    while sandbox.poll() is None:
        changed = [
            f for f in LOCAL_SRC.rglob("*.py")
            if "__pycache__" not in f.parts and mtimes.get(f) != f.stat().st_mtime
        ]
        for f in changed:
            remote = f"{REMOTE_PROJECT}/src/{f.relative_to(LOCAL_SRC).as_posix()}"
            try:
                sandbox.filesystem.make_directory(remote.rsplit("/", 1)[0])
                sandbox.filesystem.write_text(f.read_text(encoding="utf-8"), remote)
                mtimes[f] = f.stat().st_mtime
                if not first:
                    print(f"  synced {f.relative_to(LOCAL_SRC.parent).as_posix()}")
            except Exception as e:  # keep the server alive even if a sync fails
                print(f"  ⚠️ could not sync {f.name}: {e}")
        if first:
            print(f"📁 Synced {len(mtimes)} files from src/ (watching for changes).")
            first = False
        time.sleep(SYNC_INTERVAL_S)


"""
How the outputs volume works
What it is: A Modal Volume is a persistent disk on Modal's servers. The sandbox itself is temporary: when it stops, its disk is wiped. A volume mounted into the sandbox behaves like a normal folder, but its contents survive and are there again the next time you mount it.

Why it's separate from the model cache: The model cache holds data you can re-download, and it's worth sharing across all your projects. The outputs volume holds results you can't get back, and it belongs to this project only. Keeping them apart means that when the project is done, modal volume delete apart-epistemic-outputs removes exactly this project's results and nothing else.

Using it in a notebook:


import os, torch
out = os.environ["OUTPUT_DIR"]            # "/root/outputs"
os.makedirs(f"{out}/probes", exist_ok=True)
torch.save(probe.state_dict(), f"{out}/probes/layer12.pt")
df.to_csv(f"{out}/results/uncertainty_sweep.csv")
fig.savefig(f"{out}/figs/fig1.png")
Since Jupyter starts in /root/outputs, a plain torch.save(x, "probes/layer12.pt") also lands on the volume. Writing to /tmp or /root/somewhere_else does not persist.

When writes are saved: Changes are committed to the volume when the sandbox shuts down. That's one reason the finally: sandbox.terminate() matters: a clean shutdown means your writes are saved. If you want an extra copy of something important mid-session, also download it locally.

Working with it from your laptop:


modal volume ls apart-epistemic-outputs                    # browse
modal volume ls apart-epistemic-outputs /probes
modal volume get apart-epistemic-outputs /figs ./figs      # download to local
modal volume put apart-epistemic-outputs ./data /data      # upload a dataset
modal volume rm apart-epistemic-outputs /scratch -r        # delete a folder
For a new project: Copy start_jupyter.py and change only PROJECT_OUTPUTS_VOLUME, for example to "sae-features-outputs". All your projects share the model cache, and each gets its own outputs volume. modal volume list then reads like a list of your projects.
"""