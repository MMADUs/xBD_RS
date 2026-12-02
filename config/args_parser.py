# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""Command-line parsing for staged xBD training."""

import argparse
import json

from config.conf_utils import (
    DEFAULT_LOCALIZATION_CONFIG_PATH,
    DEFAULT_SEGMENTATION_CONFIG_PATH,
    load_config,
)

STAGE_CHOICES = {
    "all",
    "localization",
    "fine_tuning",
}


def _parse_json_or_string(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _argument_type(default_value):
    if isinstance(default_value, int):
        return int
    if isinstance(default_value, float):
        return float
    if isinstance(default_value, (dict, list)):
        return json.loads
    if default_value is None:
        return _parse_json_or_string
    return str


def _add_config_options(parser, config, prefix):
    for key, default_value in config.items():
        option = f"--{prefix}-" + key.replace("_", "-")
        destination = f"{prefix}__{key}"

        if isinstance(default_value, bool):
            parser.add_argument(
                option,
                dest=destination,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help=f"override {prefix} {key} (default: {default_value})",
            )
        else:
            parser.add_argument(
                option,
                dest=destination,
                type=_argument_type(default_value),
                default=argparse.SUPPRESS,
                help=f"override {prefix} {key} (default: {default_value})",
            )


def _build_parser(localization_config=None, segmentation_config=None):
    parser = argparse.ArgumentParser(description="xBD two-stage trainer script")

    parser.add_argument(
        "--stage",
        choices=sorted(STAGE_CHOICES),
        default="all",
        help="training stage to run",
    )
    parser.add_argument(
        "--localization-config",
        default=str(DEFAULT_LOCALIZATION_CONFIG_PATH),
        help="localization JSON configuration file",
    )
    parser.add_argument(
        "--segmentation-config",
        default=str(DEFAULT_SEGMENTATION_CONFIG_PATH),
        help="damage-segmentation JSON configuration file",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the merged configuration and exit",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="run training with a small deterministic dataset subset",
    )

    if localization_config is not None:
        _add_config_options(parser, localization_config, "localization")

    if segmentation_config is not None:
        _add_config_options(parser, segmentation_config, "segmentation")

    return parser


def parse_config(argv=None):
    """Load stage defaults and apply stage-prefixed CLI overrides."""
    config_parser = argparse.ArgumentParser(add_help=False)

    config_parser.add_argument("--stage", default="all")
    config_parser.add_argument(
        "--localization-config",
        default=str(DEFAULT_LOCALIZATION_CONFIG_PATH),
    )
    config_parser.add_argument(
        "--segmentation-config",
        default=str(DEFAULT_SEGMENTATION_CONFIG_PATH),
    )

    known_args, _ = config_parser.parse_known_args(argv)

    localization_config = None
    segmentation_config = None

    if known_args.stage in {"all", "localization"}:
        localization_config = load_config(known_args.localization_config)

    if known_args.stage in {"all", "fine_tuning"}:
        segmentation_config = load_config(known_args.segmentation_config)

    parser = _build_parser(localization_config, segmentation_config)
    args = vars(parser.parse_args(argv))

    print_config = args.pop("print_config")
    test_mode = args.pop("test")
    stage = args.pop("stage")

    args.pop("localization_config")
    args.pop("segmentation_config")

    for destination, value in args.items():
        prefix, key = destination.split("__", maxsplit=1)
        target_config = {
            "localization": localization_config,
            "segmentation": segmentation_config,
        }[prefix]
        target_config[key] = value

    configs = {
        "stage": stage,
        "test": test_mode,
        "localization": localization_config,
        "segmentation": segmentation_config,
    }

    if print_config:
        print(json.dumps(configs, indent=2))
        return None

    return configs
