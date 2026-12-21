#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt


METRICS = ["TAw Acc", "TAg Acc", "TAw Forg", "TAg Forg"]

# Categorical palette (fixed order, one hue per method family; never cycled) and line styles for the runs inside
# a family (e.g. lambda 1 / 3 / 6).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LINESTYLES = ["-", "--", ":", "-."]
INK, INK_2, GRID = "#1a1a1a", "#666666", "#e7e7e7"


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


def _find_log(path: Path) -> Path:
    """A log file, or a run directory (results/<...>/<run>/10/): its newest stdout-*.txt that has the final summary
    (a resumed run has several; only the last one prints the full matrices)."""
    if path.is_file():
        return path
    logs = sorted(path.glob("stdout-*.txt"), reverse=True)
    for log in logs:
        if re.search(r"^TAw Acc\s*$", log.read_text(encoding="utf-8", errors="replace"), flags=re.MULTILINE):
            return log
    raise FileNotFoundError(f"No stdout-*.txt with a 'TAw Acc' summary in {path}")


def _parse_run_arg(run_arg: str) -> Tuple[str, str, Path]:
    """
    Parse --run "Name=path" or "Name|Family=path"; path = log file or run directory. Runs of the same family share
    a color and differ in line style (family defaults to the name).
    """
    if "=" not in run_arg:
        raise ValueError(f"Invalid --run '{run_arg}'. Expected format Name[|Family]=/path/to/log_or_run_dir")
    name, p = run_arg.split("=", 1)
    name, _, family = name.partition("|")
    name, family = name.strip(), family.strip() or name.strip()
    if not name:
        raise ValueError(f"Invalid --run '{run_arg}': empty name")
    path = Path(p.strip())
    if not path.exists():
        raise FileNotFoundError(f"Log file or run directory not found: {path}")
    return name, family, _find_log(path)


def plot_multi(
    tasks: List[int],
    results: Dict[str, Dict[str, List[float]]],
    families: Dict[str, str],
    title_prefix: str,
    save_dir: Optional[Path],
    show: bool,
    task_names: Optional[List[str]] = None,
    family_order: Optional[List[str]] = None,
):
    """
    results: method_name -> metric_name -> list[float]; families: method_name -> family (color)
    """
    xlabel = "After learning task" if task_names else "After learning task #"

    fam_order = list(family_order or [])
    fam_order += [f for f in dict.fromkeys(families.values()) if f not in fam_order]
    if len(fam_order) > len(COLORS):
        raise ValueError(f"{len(fam_order)} families > {len(COLORS)} colors: group runs with Name|Family")
    seen: Dict[str, int] = {}
    style = {}
    for method_name in results:
        fam = families[method_name]
        k = seen.get(fam, 0)
        seen[fam] = k + 1
        style[method_name] = (COLORS[fam_order.index(fam)], LINESTYLES[k % len(LINESTYLES)])

    def _plot(metric_key: str, ylabel: str, title: str, fname: str):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method_name, met in results.items():
            color, ls = style[method_name]
            ax.plot(tasks, met[metric_key], color=color, linestyle=ls, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1, label=method_name)
        ax.set_xlabel(xlabel, color=INK_2)
        ax.set_ylabel(ylabel, color=INK_2)
        ax.set_title(title, color=INK, loc="left")
        ax.set_xticks(tasks)
        if task_names:
            ax.set_xticklabels(task_names, rotation=30, ha="right")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_2)
        ax.tick_params(colors=INK_2)
        ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5), labelcolor=INK)
        fig.tight_layout()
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
        help='Name[|Family]=/path/to/log_or_run_dir (3 or more); runs of one family share a color',
    )
    ap.add_argument("--family_order", nargs="+", default=None,
                    help="color slot order of the families (keeps colors fixed across charts with different runs)")
    ap.add_argument("--task_names", nargs="+", default=None, help="x tick labels, one per task (e.g. the domains)")
    ap.add_argument("--title", default="Dataset", help='Title prefix e.g. "SVHN - ViT"')
    ap.add_argument("--save_dir", default=None, help="Optional directory to save PNGs")
    ap.add_argument(
        "--no_show",
        action="store_true",
        help="Do not display plots (useful on servers); will still save if --save_dir is set",
    )
    args = ap.parse_args()

    runs: List[Tuple[str, str, Path]] = [_parse_run_arg(r) for r in args.run]
    if len(runs) < 3:
        raise ValueError("Provide at least 3 --run arguments (3 methods).")

    # Parse all logs
    results: Dict[str, Dict[str, List[float]]] = {}
    n_tasks: Optional[int] = None

    families: Dict[str, str] = {}
    for method_name, family, path in runs:
        print(f"{method_name}: {path}")
        parsed = parse_log_file(path)
        families[method_name] = family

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
    if args.task_names is not None and len(args.task_names) != n_tasks:
        raise ValueError(f"--task_names has {len(args.task_names)} names, runs have {n_tasks} tasks")

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    plot_multi(
        tasks=tasks,
        results=results,
        families=families,
        title_prefix=args.title,
        save_dir=save_dir,
        show=(not args.no_show),
        task_names=args.task_names,
        family_order=args.family_order,
    )


if __name__ == "__main__":
    main()
