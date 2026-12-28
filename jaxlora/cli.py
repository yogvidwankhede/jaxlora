"""Command line: every experiment is described by a TOML file in configs/."""
from __future__ import annotations

import argparse

from . import config as config_module
from .reproduce import DEFAULT_STAGES, STAGES, reproduce


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jaxlora", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("sweep", "train every run in a file, skipping finished ones"),
                       ("parity", "compare JAX with PyTorch"), ("bench", "time compile and step")):
        p = commands.add_parser(name, help=text)
        p.add_argument("config")
        p.add_argument("--out", required=True, help="directory (sweep) or JSON file")
        p.add_argument("--lock", help="directory used as a mkdir lock while computing")
        if name == "parity":
            p.add_argument("--control", action="store_true", help="also compare JAX with a perturbed JAX run")
        if name == "sweep":
            p.add_argument("--seed", type=int, help="only the runs with this seed")
    p = commands.add_parser("reproduce", help="rerun the committed experiments and compare")
    p.add_argument("stages", nargs="*", help=f"any of {', '.join(STAGES)}; default: all but followup")
    p.add_argument("--out", help="default: reproduced, or reproduced-smoke")
    p.add_argument("--smoke", action="store_true", help="minutes, not hours: two tiny runs per config file")
    p.add_argument("--lock", help="directory used as a mkdir lock while computing")
    p = commands.add_parser("compare", help="paired difference between two saved runs")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--runs", default="results/runs", help="directory holding run a (and b)")
    p.add_argument("--against", help="directory holding run b, if different")
    p = commands.add_parser("rates", help="best learning rate per configuration in a directory of dev runs")
    p.add_argument("runs")
    p = commands.add_parser("report", help="print the tables, or write them into Markdown files")
    p.add_argument("results", help="directory holding runs/, bench.json and the parity files")
    p.add_argument("--into", nargs="*", default=[])
    p.add_argument("--figure", help="also write the ablation figure to this SVG file")
    args = parser.parse_args(argv)

    if args.command == "reproduce":
        unknown = set(args.stages) - set(STAGES)
        if unknown:
            parser.error(f"unknown stage: {', '.join(sorted(unknown))}")
        out = args.out or ("reproduced-smoke" if args.smoke else "reproduced")
        reproduce(args.stages or list(DEFAULT_STAGES), out, args.smoke, args.lock)
        return
    if args.command == "compare":
        from .report import compare
        print(compare(args.runs, args.a, args.b, args.against))
        return

    if args.command == "rates":
        from .report import best_rates, load_runs
        for name, rate in best_rates(load_runs(args.runs)).items():
            print(f"{name}: {rate:g}")
        return
    if args.command == "report":
        from . import report
        generated = report.blocks(args.results)
        for path in args.into:
            report.embed(path, generated)
        if args.figure:
            with open(args.figure, "w") as f:
                f.write(report.figure(report.load_runs(f"{args.results}/runs"), "full"))
        print("\n".join(generated.values()), end="")
        return

    configs = config_module.load(args.config)
    if args.command == "sweep":
        from .sweep import sweep
        sweep([c for c in configs if args.seed is None or c.seed == args.seed], args.out, args.lock)
        return
    if args.command == "parity":
        from .parity import compare_all
        compare_all(configs, args.out, args.lock, args.control)
    else:
        from .bench import benchmark
        from .runner import write_json
        from .sweep import directory_lock
        with directory_lock(args.lock):
            write_json(args.out, benchmark(configs[0]))


if __name__ == "__main__":
    main()
