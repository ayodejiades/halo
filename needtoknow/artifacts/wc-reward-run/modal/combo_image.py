"""One image with both halves of Halo's single-host layout: the training image as is, and the vLLM image's Python
packages and patches in their own environment at /opt/vllm-root, so the trainer and the server each import their own
torch, transformers and NCCL, as they would in the two containers of docker-compose.vllm.yml."""

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VROOT = "/opt/vllm-root"
VSITE = f"{VROOT}/lib/python3.12/site-packages"

VLLM_ENV = {  # the vLLM image's own settings, pointed at the copied packages
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "VLLM_NCCL_SO_PATH": f"{VSITE}/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
}

combo_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .dockerfile_commands([
        f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VSITE}",
        f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
        f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
    ])
    .run_commands(
        "command -v python || ln -s \"$(command -v python3)\" /usr/local/bin/python",
        f"mkdir -p {VROOT}/bin && ln -sf /usr/bin/python3 {VROOT}/bin/python",
        f"printf 'home = /usr/bin\\ninclude-system-site-packages = false\\nversion = 3.12\\n' > {VROOT}/pyvenv.cfg",
    )
    .add_local_python_source("combo_image")  # this file, so the containers can import it too
)
