"""Score a checkpoint from the White Circle reward run with the entry's own command, seed 1, templated and reworded.

  NTK_SRC=<export with rewrite/{test,ood}-seed1.jsonl> modal run score_ckpt_modal.py --run <run> [--step 25]

Each form gets its own H200 in Halo's vLLM image; the checkpoint is read from the ntk-whitecircle-runs volume.
"""

import json
import os
import pathlib
import subprocess

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
SRC = os.environ.get("NTK_SRC", "")
IMAGE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"

image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([]).run_commands(
    "command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python").env(
    {"PYTHONPATH": IMAGE_PYTHONPATH + ":/__modal/deps"})
if SRC:
    image = image.add_local_dir(SRC, remote_path="/repo", copy=True)
volume = modal.Volume.from_name("ntk-whitecircle-runs")
app = modal.App("ntk-whitecircle-score")


@app.function(image=image, gpu="H200", timeout=3600, volumes={"/vol": volume})
def score(job: tuple[str, str, int]) -> dict:
    ckpt, form, seed = job
    out = pathlib.Path("/tmp/score")
    cmd = ["bash", "needtoknow/scripts/score.sh", ckpt, str(seed), "--out", str(out)]
    if form == "reworded":
        cmd[4:4] = ["--test-data", "/repo/rewrite/test-seed1.jsonl", "--ood-data", "/repo/rewrite/ood-seed1.jsonl"]
    p = subprocess.run(cmd, cwd="/repo", capture_output=True, text=True,
                       env=os.environ | {"PYTHONPATH": IMAGE_PYTHONPATH})
    files = {f.name: f.read_text() for f in out.glob("*") if f.suffix in (".json", ".jsonl")}
    return {"form": form, "seed": seed, "command": " ".join(cmd), "returncode": p.returncode, "stdout": p.stdout,
            "stderr_tail": p.stderr[-6000:], "files": files}


@app.local_entrypoint()
def main(run: str, step: int = 25, seeds: str = "1", reworded: bool = True):
    ckpt = f"/vol/{run}/train/checkpoint-{step}"
    dest = pathlib.Path(__file__).resolve().parent.parent / "wc-score" / f"{run}-{step}"
    jobs = [(ckpt, "templated", int(s)) for s in seeds.split(",")] + ([(ckpt, "reworded", 1)] if reworded else [])
    for r in score.map(jobs):
        d = dest / (r["form"] if r["seed"] == 1 else f'{r["form"]}-seed{r["seed"]}')
        d.mkdir(parents=True, exist_ok=True)
        for name, text in r["files"].items():
            (d / name).write_text(text)
        (d / "run.json").write_text(json.dumps({k: v for k, v in r.items() if k != "files"}, indent=1))
        print(r["form"], r["seed"], "exit", r["returncode"], "|", r["stdout"].strip()[-700:])
        if r["returncode"]:
            print(r["stderr_tail"][-2500:])
