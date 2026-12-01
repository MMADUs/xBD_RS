# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Load JSON experiment configuration.
"""

import json
from pathlib import Path


DEFAULT_CONFIG_PATH = Path(__file__).with_name("default.json")


def load_config(config_path=DEFAULT_CONFIG_PATH):
    """
    Load a JSON configuration file as a dictionary.

    Args:
        config_path:
            JSON file to load, defaulting to ``config/default.json``
    """
    with open(config_path, "r", encoding="utf-8") as config_file:
        return json.load(config_file)
