"""Rerun Need-to-Know's eval_command on Modal, in Halo's public vLLM image, from a clean export of the branch.

  NTK_SRC=<export dir> modal run ntk_modal.py --what check             tests and tools in the image, CPU only
  NTK_SRC=<export dir> modal run ntk_modal.py --what score --seed 1    the manifest's command on one H200

No token is passed unless NTK_HF_SECRET names a Modal secret that holds HF_TOKEN.
"""

import json
import os
import pathlib
import subprocess

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "ayodejiades/need-to-know-ministral-3-3b"
SRC = os.environ.get("NTK_SRC", "")
SECRET = os.environ.get("NTK_HF_SECRET", "")
IMAGE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"  # the image's own value; its sitecustomize shadows Modal's

image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([]).run_commands(
    "echo PY: $(command -v python3) $(python3 --version) python=$(command -v python || echo none)",
    "command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
    "ls /opt/vllm_patches /opt/nccl_compat").env({"PYTHONPATH": IMAGE_PYTHONPATH + ":/__modal/deps"})
if SRC:
    image = image.add_local_dir(SRC, remote_path="/repo", copy=True)
app = modal.App("ntk-rerun")


def image_env() -> dict:
    """The environment the image itself gives, minus Modal's additions to the Python path."""
    return os.environ | {"PYTHONPATH": IMAGE_PYTHONPATH}


def sh(cmd: str, cwd: str = "/repo") -> str:
    p = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, env=image_env())
    return f"$ {cmd}\n[exit {p.returncode}]\n{p.stdout[-4000:]}{p.stderr[-4000:]}"


@app.function(image=image, cpu=4, memory=16384, timeout=1800)
def check() -> str:
    return "\n".join([
        sh("which vllm python3; python3 --version; echo PYTHONPATH=$PYTHONPATH; python3 -c 'import vllm, halo; print(\"vllm\", vllm.__version__)'"),
        sh("env | grep -c '^HF_TOKEN=' || true"),
        sh("python3 -m unittest discover -s tests -t . 2>&1 | tail -4", cwd="/repo/needtoknow"),
    ])


@app.function(image=image, gpu="H200", timeout=3600, secrets=[modal.Secret.from_name(SECRET)] if SECRET else [])
def score(model: str, seed: int) -> dict:
    marker = pathlib.Path("/tmp/ntk-marker")
    marker.touch()
    p = subprocess.run(["bash", "needtoknow/scripts/score.sh", model, str(seed)], cwd="/repo",
                       capture_output=True, text=True, env=image_env())
    written = subprocess.run(["bash", "-c", "find /repo -newer /tmp/ntk-marker -type f -not -path '*/__pycache__/*'"],
                             capture_output=True, text=True).stdout.split()
    files = {}
    for f in pathlib.Path("/tmp/needtoknow-score").rglob("*.json"):
        files[str(f)] = f.read_text()
    return {"returncode": p.returncode, "stdout": p.stdout, "stderr_tail": p.stderr[-6000:],
            "written_into_repo": written, "files": files, "token_passed": bool(SECRET)}


@app.local_entrypoint()
def main(what: str = "check", model: str = MODEL, seed: int = 1):
    if what == "check":
        print(check.remote())
        return
    out = score.remote(model, seed)
    dest = pathlib.Path(__file__).with_name(f"modal-score-seed{seed}")
    dest.mkdir(exist_ok=True)
    (dest / "result.json").write_text(json.dumps(out, indent=1))
    print("exit", out["returncode"], "| token passed:", out["token_passed"])
    print("written into the repo:", out["written_into_repo"] or "nothing")
    print("stdout:", out["stdout"][-3000:])
    print("stderr tail:", out["stderr_tail"][-2500:])
