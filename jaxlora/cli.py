"""Command line: every experiment is described by a TOML file in configs/."""
from __future__ import annotations

import argparse
import json

from . import config as config_module


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jaxlora", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("sweep", "train every run in a file, skipping finished ones"),
                       ("parity", "compare JAX with PyTorch"), ("bench", "time compile and step")):
        p = commands.add_parser(name, help=text)
        p.add_argument("config")
        p.add_argument("--out", required=True, help="directory (sweep) or JSON file")
        p.add_argument("--lock", help="directory used as a mkdir lock while computing")
    p = commands.add_parser("report", help="print the results table, or write it into Markdown files")
    p.add_argument("runs")
    p.add_argument("--reference", default="full")
    p.add_argument("--into", nargs="*", default=[])
    args = parser.parse_args(argv)

    if args.command == "report":
        from . import report
        block = report.table(report.load_runs(args.runs), args.reference)
        for path in args.into:
            report.embed(path, block)
        print(block, end="")
        return

    configs = config_module.load(args.config)
    if args.command == "sweep":
        from .sweep import sweep
        sweep(configs, args.out, args.lock)
        return
    from .runner import write_json
    from .sweep import directory_lock
    if args.command == "parity":
        from .parity import compare
        rows = []
        for c in configs:
            rows.append(compare(c, args.lock))
            print(json.dumps(rows[-1]), flush=True)
            write_json(args.out, rows)
    else:
        from .bench import benchmark
        with directory_lock(args.lock):
            write_json(args.out, benchmark(configs[0]))


if __name__ == "__main__":
    main()
