# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Load JSON experiment configuration.
"""

import json
from pathlib import Path

CONFIG_DIR = Path(__file__).parent

DEFAULT_LOCALIZATION_CONFIG_PATH = CONFIG_DIR / "default_localization.json"
DEFAULT_SEGMENTATION_CONFIG_PATH = CONFIG_DIR / "default_segmentation.json"


def load_config(config_path):
    """
    Load a JSON configuration file as a dictionary.

    Args:
        config_path:
            JSON configuration file to load
    """
    with open(config_path, "r", encoding="utf-8") as config_file:
        return json.load(config_file)
