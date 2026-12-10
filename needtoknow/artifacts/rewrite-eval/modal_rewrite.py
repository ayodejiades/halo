"""Score Need-to-Know and its base model on the rewritten seed-1 messages, on Modal, in Halo's public vLLM image.

  NTK_SRC=<clean git archive, with rewrite/test-seed1.jsonl and rewrite/ood-seed1.jsonl from
           python needtoknow/scripts/rewrite_eval.py --seed 1 --out rewrite> modal run modal_rewrite.py

Each model gets its own H200 and runs the entry's own command, bash needtoknow/scripts/score.sh <model> 1, with
--test-data and --ood-data pointing at the rewritten rows. No token is passed: both models are public.
"""

import json
import os
import pathlib
import subprocess

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODELS = ["ayodejiades/need-to-know-ministral-3-3b", "mistralai/Ministral-3-3B-Instruct-2512-BF16"]
SRC = os.environ.get("NTK_SRC", "")
IMAGE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"  # the image's own value; its sitecustomize shadows Modal's

image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([]).run_commands(
    "command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python").env(
    {"PYTHONPATH": IMAGE_PYTHONPATH + ":/__modal/deps"})
if SRC:
    image = image.add_local_dir(SRC, remote_path="/repo", copy=True)
app = modal.App("ntk-rewrite-eval")


@app.function(image=image, gpu="H200", timeout=3600)
def score(model: str) -> dict:
    out = pathlib.Path("/tmp/rewrite-score")
    cmd = ["bash", "needtoknow/scripts/score.sh", model, "1", "--test-data", "/repo/rewrite/test-seed1.jsonl",
           "--ood-data", "/repo/rewrite/ood-seed1.jsonl", "--out", str(out)]
    p = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                       env=os.environ | {"PYTHONPATH": IMAGE_PYTHONPATH})
    files = {f.name: f.read_text() for f in out.glob("*") if f.suffix in (".json", ".jsonl")}
    return {"model": model, "command": " ".join(cmd), "returncode": p.returncode, "stdout": p.stdout,
            "stderr_tail": p.stderr[-6000:], "files": files}


@app.local_entrypoint()
def main():
    dest = pathlib.Path(__file__).with_name("rewrite-score")
    dest.mkdir(exist_ok=True)
    for r in score.map(MODELS):
        slug = "need-to-know" if "need-to-know" in r["model"] else "base"
        d = dest / slug
        d.mkdir(exist_ok=True)
        for name, text in r["files"].items():
            (d / name).write_text(text)
        (d / "run.json").write_text(json.dumps({k: v for k, v in r.items() if k != "files"}, indent=1))
        print(slug, "exit", r["returncode"], "|", r["stdout"].strip()[-600:])
        if r["returncode"]:
            print(r["stderr_tail"][-2000:])
