"""Reporting utilities: 4-table formatting, diagnostic plots, and W&B logging."""

from .plots import generate_diagnostic_plots
from .tables import generate_all_tables
from .wandb_logger import init_wandb_run, log_results_to_wandb

__all__ = [
    "generate_all_tables",
    "generate_diagnostic_plots",
    "init_wandb_run",
    "log_results_to_wandb",
]
