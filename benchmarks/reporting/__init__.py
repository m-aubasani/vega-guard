"""Reporting utilities: Table 1a formatting, diagnostic plots, and W&B logging."""

from .plots import generate_diagnostic_plots
from .tables import generate_table1a
from .wandb_logger import init_wandb_run, log_results_to_wandb

__all__ = [
    "generate_diagnostic_plots",
    "generate_table1a",
    "init_wandb_run",
    "log_results_to_wandb",
]
