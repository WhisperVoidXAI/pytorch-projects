"""ptlab — small shared toolkit used by every project in this repository.

It removes boilerplate (device selection, seeding, CLI flags, training/evaluation loops,
checkpoints, plots) so each project file only contains what it is about.
"""

from .cli import base_parser, setup
from .data import image_datasets, make_loaders
from .training import History, evaluate, fit, predict_all
from .utils import count_parameters, get_device, output_dir, save_checkpoint, set_seed

__all__ = [
    "History",
    "base_parser",
    "count_parameters",
    "evaluate",
    "fit",
    "get_device",
    "image_datasets",
    "make_loaders",
    "output_dir",
    "predict_all",
    "save_checkpoint",
    "set_seed",
    "setup",
]
