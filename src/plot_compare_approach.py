#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt


METRICS = ["TAw Acc", "TAg Acc", "TAw Forg", "TAg Forg"]


def _extract_summary_block(text: str, header: str) -> str:
    m = re.search(rf"^{re.escape(header)}\s*$", text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"Could not find summary header '{header}' in log.")
    start = m.end()

    end_candidates = []
    m2 = re.search(r"^\*{10,}\s*$", text[start:], flags=re.MULTILINE)
    if m2:
        end_candidates.append(start + m2.start())
    m3 = re.search(r"^\s*Done!\s*$", text[start:], flags=re.MULTILINE)
    if m3:
        end_candidates.append(start + m3.start())

    end = min(end_candidates) if end_candidates else len(text)
    return text[start:end]


def _parse_avg_values(block: str) -> List[float]:
    avgs: List[float] = []
    for line in block.splitlines():
        if "Avg.:" in line:
            m = re.search(r"Avg\.\:\s*([\-0-9.]+)%", line)
            if m:
                avgs.append(float(m.group(1)))
    return avgs


def _ensure_length(key: str, values: List[float], target_len: int) -> List[float]:
    """
    FACIL logs often omit 'Avg.: ...' on the first forgetting row (after Task 0),
    so forgetting avgs can be length target_len-1. In that case we prepend 0.0.
    """
    if len(values) == target_len:
        return values

    if key in ("TAw Forg", "TAg Forg") and len(values) == target_len - 1:
        return [0.0] + values

    raise ValueError(
        f"Unexpected length for {key}: got {len(values)}, expected {target_len} "
        f"(or {target_len-1} for forgetting)."
    )


def parse_log_file(path: Path) -> Dict[str, List[float]]:
    text = path.read_text(encoding="utf-8", errors="replace")

    out: Dict[str, List[float]] = {}
    for key in METRICS:
        block = _extract_summary_block(text, key)
        out[key] = _parse_avg_values(block)

    n_tasks = len(out["TAw Acc"])
    if n_tasks == 0:
        raise ValueError(f"Could not infer number of tasks from TAw Acc in {path}")

    for key in out:
        out[key] = _ensure_length(key, out[key], n_tasks)

    return out


def _parse_run_arg(run_arg: str) -> Tuple[str, Path]:
    """
    Parse --run "MethodName=/path/to/log.out"
    """
    if "=" not in run_arg:
        raise ValueError(f"Invalid --run '{run_arg}'. Expected format Name=/path/to/log.out")
    name, p = run_arg.split("=", 1)
    name = name.strip()
    p = p.strip()
    if not name:
        raise ValueError(f"Invalid --run '{run_arg}': empty name")
    path = Path(p)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")
    return name, path


def plot_multi(
    tasks: List[int],
    results: Dict[str, Dict[str, List[float]]],
    title_prefix: str,
    save_dir: Optional[Path],
    show: bool,
):
    """
    results: method_name -> metric_name -> list[float]
    """

    def _plot(metric_key: str, ylabel: str, title: str, fname: str):
        plt.figure()
        for method_name, met in results.items():
            plt.plot(tasks, met[metric_key], marker="o", label=method_name)
        plt.xlabel("After learning task #")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.xticks(tasks)
        plt.ylim(0, 100)
        plt.legend()
        plt.tight_layout()
        if save_dir is not None:
            plt.savefig(save_dir / fname, dpi=200)
        if show:
            plt.show()
        else:
            plt.close()

    _plot(
        "TAw Acc",
        "Avg TAw Accuracy (%)",
        f"{title_prefix} - Avg Task-Aware Accuracy",
        "taw_acc.png",
    )
    _plot(
        "TAg Acc",
        "Avg TAg Accuracy (%)",
        f"{title_prefix} - Avg Task-Agnostic Accuracy",
        "tag_acc.png",
    )
    _plot(
        "TAw Forg",
        "Avg TAw Forgetting (%)",
        f"{title_prefix} - Avg Task-Aware Forgetting",
        "taw_forg.png",
    )
    _plot(
        "TAg Forg",
        "Avg TAg Forgetting (%)",
        f"{title_prefix} - Avg Task-Agnostic Forgetting",
        "tag_forg.png",
    )


def main():
    ap = argparse.ArgumentParser(
        description="Compare 3+ methods from FACIL output logs and plot metrics."
    )
    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help='MethodName=/path/to/log.out (use 3 times for 3 methods, or more)',
    )
    ap.add_argument("--title", default="Dataset", help='Title prefix e.g. "SVHN - ViT"')
    ap.add_argument("--save_dir", default=None, help="Optional directory to save PNGs")
    ap.add_argument(
        "--no_show",
        action="store_true",
        help="Do not display plots (useful on servers); will still save if --save_dir is set",
    )
    args = ap.parse_args()

    runs: List[Tuple[str, Path]] = [_parse_run_arg(r) for r in args.run]
    if len(runs) < 3:
        raise ValueError("Provide at least 3 --run arguments (3 methods).")

    # Parse all logs
    results: Dict[str, Dict[str, List[float]]] = {}
    n_tasks: Optional[int] = None

    for method_name, path in runs:
        parsed = parse_log_file(path)

        if n_tasks is None:
            n_tasks = len(parsed["TAw Acc"])
        else:
            # sanity check: ensure same number of tasks across methods
            if len(parsed["TAw Acc"]) != n_tasks:
                raise ValueError(
                    f"Task count mismatch: {method_name} has {len(parsed['TAw Acc'])} tasks, "
                    f"expected {n_tasks}."
                )

        results[method_name] = parsed

    assert n_tasks is not None
    tasks = list(range(n_tasks))

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    plot_multi(
        tasks=tasks,
        results=results,
        title_prefix=args.title,
        save_dir=save_dir,
        show=(not args.no_show),
    )


if __name__ == "__main__":
    main()
