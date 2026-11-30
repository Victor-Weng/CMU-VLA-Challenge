"""Google Colab GPU scaling entrypoint for CMU-VLA World Model + Diffusion VLA."""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    cmd = [sys.executable, "-m", "vla_world_model.train_and_eval", "--preset", "colab"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
