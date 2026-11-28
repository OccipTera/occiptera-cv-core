"""Show where the settings of this process come from: ``python -m cvf_core.settings.show``.

Prints one summary line and a table of every key the sources know of, with the layer it came from
and its value (secrets masked unless ``--reveal``). The options only change the copy of the
environment the load runs on, so the command never changes this process's settings.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from cvf_core.settings.source import SettingsSourceError, apply_settings_sources, describe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cvf_core.settings.show", description=__doc__)
    parser.add_argument("--file", help="the service's settings file (appsettings.json), as CVF_SETTINGS_FILE")
    parser.add_argument("--endpoint", help="the App Configuration endpoint, as APP_CONFIG_ENDPOINT")
    parser.add_argument("--label", help="the service's label, as APP_CONFIG_LABEL")
    parser.add_argument("--reveal", action="store_true", help="print secret values instead of ***")
    args = parser.parse_args(argv)

    env = dict(os.environ)
    for name, value in (("CVF_SETTINGS_FILE", args.file), ("APP_CONFIG_ENDPOINT", args.endpoint), ("APP_CONFIG_LABEL", args.label)):
        if value is not None:
            env[name] = value
    try:
        report = apply_settings_sources(env, defaults_file=Path(args.file) if args.file else None)
    except SettingsSourceError as error:
        sys.stderr.write(f"{error}\n")
        return 1
    sys.stdout.write(f"{report.summary()}\n")
    rows = describe(report, env, reveal=args.reveal)
    width = max((len(key) for key, _, _ in rows), default=3)
    origin_width = max((len(origin) for _, origin, _ in rows), default=6)
    sys.stdout.write(f"{'KEY':<{width}}  {'ORIGIN':<{origin_width}}  VALUE\n")
    for key, origin, value in rows:
        sys.stdout.write(f"{key:<{width}}  {origin:<{origin_width}}  {value}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
