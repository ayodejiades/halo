"""Launch Halo's environmental GRPO with the needtoknow environment registered.

  torchrun --nproc_per_node=2 scripts/train_env_grpo.py configs/env-grpo-ministral3-3b.yaml

Run it from the root of the Halo checkout, inside the Halo image, with both the checkout and this project on
PYTHONPATH so every Ray actor imports the same code:
  PYTHONPATH=$PWD:$PWD/needtoknow torchrun --nproc_per_node=2 needtoknow/scripts/train_env_grpo.py <config>
"""

import needtoknow.halo_env  # noqa: F401  registers environment_type "needtoknow"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
