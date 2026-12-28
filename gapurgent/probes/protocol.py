"""Fixed L24 probe inputs and optimization budgets on D14."""
from pathlib import Path

import yaml

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/probes_l24.yaml").read_text())
TASKS = CONFIG["tasks"]
SEED, SNR = CONFIG["seed"], CONFIG["snr"]
