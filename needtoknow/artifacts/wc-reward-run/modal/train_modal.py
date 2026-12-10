"""Need-to-Know with White Circle in the reward, on Modal: Halo's single-host layout in one container.

docker-compose.vllm.yml runs the vLLM server and the trainer as two containers on one host. Here one container with
three H200s does the same: the vLLM server on GPU 2, from the vLLM image's packages kept in their own environment
(combo_image.py), and the trainer on GPUs 0 and 1 with the training image's own stack. The trainer reaches the server
at 127.0.0.1:8000 and the weight-sync group forms on the same host.

  NTK_SRC=<clean export of the repo> modal run --detach train_modal.py --what smoke     # 2 steps
  NTK_SRC=<clean export of the repo> modal run --detach train_modal.py --what train     # 25 steps

WHITECIRCLE_API_KEY, WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_POLICY_ID come from needtoknow/.env on this machine as
an ephemeral secret; nothing is printed or stored. Outputs go to the Modal volume ntk-whitecircle-runs.
"""

import os
import pathlib
import re
import time

import modal

from combo_image import VLLM_ENV, VROOT, combo_image

SRC = os.environ.get("NTK_SRC", "")
ENV_FILE = pathlib.Path(os.environ.get("NTK_ENV_FILE", "needtoknow/.env"))
MODEL = "ayodejiades/need-to-know-ministral-3-3b"
CONFIG = "needtoknow/configs/env-grpo-ministral3-3b-whitecircle.yaml"
GROUP_PORT = 51216

image = combo_image.add_local_dir(SRC, remote_path="/repo") if SRC else combo_image
volume = modal.Volume.from_name("ntk-whitecircle-runs", create_if_missing=True)
app = modal.App("ntk-whitecircle-train")


def wc_secret() -> list:
    if not modal.is_local():
        return [modal.Secret.from_dict({})]  # a stand-in: the container hydrates it from the id sent at launch
    want = ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_POLICY_ID")
    vals = {}
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            v = re.sub(r"(^|\s+)#.*$", "", v).strip().strip('"').strip("'")
            if sep and k in want and v:
                vals[k] = v
    return [modal.Secret.from_dict(vals)] if len(vals) == len(want) else []


@app.function(image=image, gpu="H200:3", timeout=5 * 3600, volumes={"/vol": volume}, secrets=wc_secret(),
              cpu=32, memory=262144)
def train(run: str, max_steps: int) -> str:
    import shutil
    import subprocess
    import threading
    import urllib.request

    out = pathlib.Path("/vol") / run
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def commit_loop():
        while not stop.wait(60):
            try:
                volume.commit()
            except Exception:
                pass
    threading.Thread(target=commit_loop, daemon=True).start()

    base = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONUNBUFFERED": "1", "HF_HOME": "/tmp/hf"}
    vlog = open(out / "vllm.log", "w")
    vllm = subprocess.Popen(
        [f"{VROOT}/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", MODEL, "--host", "127.0.0.1",
         "--port", "8000", "--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf",
         "--max-model-len", "16384", "--weight-transfer-config", '{"backend":"nccl"}', "--return-tokens-as-token-ids",
         "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", "--enable-auto-tool-choice",
         "--tool-call-parser", "mistral"],
        stdout=vlog, stderr=subprocess.STDOUT, env=base | VLLM_ENV | {"CUDA_VISIBLE_DEVICES": "2"},
        # not the image's /workspace: `python -m` puts the working folder first on sys.path, and the Halo checkout
        # there would shadow the server's pickle shim for halo.weight_sync.transport.nccl_library
        cwd=VROOT)
    torch_p = None
    try:
        shutil.rmtree("/tmp/run", ignore_errors=True)
        shutil.copytree("/repo", "/tmp/run")
        os.chdir("/tmp/run")
        from huggingface_hub import hf_hub_download
        hf_hub_download("ayodejiades/need-to-know", "train.jsonl", repo_type="dataset", local_dir="needtoknow/data")
        cfg = pathlib.Path(CONFIG).read_text()
        cfg = cfg.replace("- data/train.jsonl", "- /tmp/run/needtoknow/data/train.jsonl")
        cfg = re.sub(r"(?m)^output_dir: .*$", f"output_dir: {out / 'train'}", cfg)  # Halo wants it empty
        cfg = re.sub(r"(?m)^max_steps: .*$", f"max_steps: {max_steps}", cfg)
        cfg = re.sub(r"(?m)^rollout_server_url: .*$\n", "", cfg)
        public = cfg + (f"rollout_connection_timeout: 1200\nrollout_server_configs:\n"
                        f"  - url: \"http://127.0.0.1:8000\"\n    group_port: {GROUP_PORT}\n")
        (out / "config.yaml").write_text(public)  # with the White Circle ids still placeholders
        job = public.replace("WHITECIRCLE_ENVIRONMENT_ID", os.environ["WHITECIRCLE_ENVIRONMENT_ID"]).replace(
            "WHITECIRCLE_POLICY_ID", os.environ["WHITECIRCLE_POLICY_ID"])
        pathlib.Path("needtoknow/configs/job.yaml").write_text(job)

        for _ in range(240):  # up to 20 minutes for the server to load
            if vllm.poll() is not None:
                return "vLLM exited before it was ready:\n" + (out / "vllm.log").read_text()[-4000:]
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(5)
        else:
            return "vLLM never became ready:\n" + (out / "vllm.log").read_text()[-4000:]

        env = base | {"CUDA_VISIBLE_DEVICES": "0,1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                      "OMP_NUM_THREADS": "8", "RAY_prestart_worker_first_driver": "0", "RAY_num_server_call_thread": "2",
                      "PYTHONPATH": "/tmp/run:/tmp/run/needtoknow", "NCCL_DEBUG": "WARN"}
        with open(out / "train.log", "w") as log:
            torch_p = subprocess.Popen(["torchrun", "--nproc_per_node=2", "needtoknow/scripts/train_env_grpo.py",
                                        "needtoknow/configs/job.yaml"], stdout=log, stderr=subprocess.STDOUT, env=env)
            while torch_p.poll() is None:
                if vllm.poll() is not None:  # the server died: stop rather than wait out the trainer's timeouts
                    torch_p.terminate()
                    torch_p.wait(timeout=120)
                    return "vLLM died during training:\n" + (out / "vllm.log").read_text()[-4000:]
                time.sleep(15)
        return f"trainer exit {torch_p.returncode}\n" + (out / "train.log").read_text()[-6000:]
    finally:
        if torch_p and torch_p.poll() is None:
            torch_p.kill()
        vllm.terminate()
        try:
            vllm.wait(timeout=60)
        except Exception:
            vllm.kill()
        stop.set()
        volume.commit()


@app.local_entrypoint()
def main(what: str = "smoke", run: str = ""):
    assert wc_secret(), "WHITECIRCLE_* values missing from .env"
    steps = 2 if what == "smoke" else 25
    run = run or f"ntk-wc-{what}-{time.strftime('%m%d-%H%M')}"
    print(f"run {run}: {steps} steps; outputs in volume ntk-whitecircle-runs/{run}")
    print(train.remote(run, steps))
