"""Show where the settings of this process come from: ``python -m cvf_core.settings.show``.

Prints one summary line and a table of every key the sources know of, with the layer it came from
and its value (secrets masked unless ``--reveal``). The options only change the copy of the
environment the load runs on, so the command never changes this process's settings.
"""

from __future__ import annotations

import argparse
import os
import sys

from cvf_core.settings.source import SettingsSourceError, apply_settings_sources, describe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cvf_core.settings.show", description=__doc__)
    parser.add_argument("--profile", help="the profile to load, as CVF_PROFILE")
    parser.add_argument("--config-dir", help="the folder that holds the profiles, as CVF_CONFIG_DIR")
    parser.add_argument("--overlays", help="comma-separated overlay names, as CVF_CONFIG_OVERLAYS")
    parser.add_argument("--reveal", action="store_true", help="print secret values instead of ***")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    if args.profile is not None:
        env["CVF_PROFILE"] = args.profile
    if args.config_dir is not None:
        env["CVF_CONFIG_DIR"] = args.config_dir
    if args.overlays is not None:
        env["CVF_CONFIG_OVERLAYS"] = args.overlays
    try:
        report = apply_settings_sources(env)
    except SettingsSourceError as error:
        print(error)
        return 1

    print(report.summary())
    rows = describe(report, env, reveal=args.reveal)
    if rows:
        key_width = max(len("KEY"), max(len(key) for key, _, _ in rows))
        origin_width = max(len("ORIGIN"), max(len(origin) for _, origin, _ in rows))
        print(f"{'KEY':<{key_width}}  {'ORIGIN':<{origin_width}}  VALUE")
        for key, origin, value in rows:
            print(f"{key:<{key_width}}  {origin:<{origin_width}}  {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
