import argparse
import glob
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# 15 high-contrast, colorblind-friendly-ish colors readable on a white background
PALETTE_15 = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#ff7f0e",  # orange
    "#17becf",  # cyan
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # slate gray
    "#bcbd22",  # olive
    "#0b3c5d",  # navy
    "#b2182b",  # dark crimson
    "#1b7837",  # dark green
    "#542788",  # deep violet
    "#008080",  # deep teal
]

MARKERS_15 = [
    "o", "s", "^", "D", "v",
    "P", "X", "<", ">", "h",
    "*", "p", "d", "8", "H",
]

TARGET_THRESHOLDS = {
    "COARSE": 1e-6,
    "FINE": 1e-10,
}

FILE_PATTERN = re.compile(
    r"optimization_summary_[^_]+_(\d+)q_(COARSE|FINE)_(\d{8}_\d{6}_\d+)\.csv$"
)


def load_runs(folder: Path) -> dict[tuple[int, str], list[dict]]:
    grouped: dict[tuple[int, str], list[dict]] = {}
    for path_str in sorted(glob.glob(str(folder / "optimization_summary_*.csv"))):
        path = Path(path_str)
        match = FILE_PATTERN.match(path.name)
        if not match:
            continue
        n_qubits = int(match.group(1))
        stage = match.group(2)
        run_ts = match.group(3)
        df = pd.read_csv(path)
        if df.empty:
            continue
        seed = str(df["Seed"].iloc[0])
        gap = float(df["analyticalgap"].iloc[0]) if "analyticalgap" in df.columns else np.nan
        grouped.setdefault((n_qubits, stage), []).append(
            {
                "path": path,
                "n_qubits": n_qubits,
                "stage": stage,
                "run_ts": run_ts,
                "seed": seed,
                "gap": gap,
                "df": df,
            }
        )
    return grouped


def build_seed_styles(grouped: dict[tuple[int, str], list[dict]], n_qubits: int) -> dict[str, dict]:
    """Assign each seed a consistent color, marker, and label across COARSE and FINE."""
    seed_info: dict[str, dict] = {}
    for stage in ("COARSE", "FINE"):
        for run in grouped.get((n_qubits, stage), []):
            seed_info.setdefault(run["seed"], {"seed": run["seed"], "gap": run["gap"]})

    # Order seeds by analytical gap ascending (smallest gap = hardest)
    ordered = sorted(seed_info.values(), key=lambda x: (np.isnan(x["gap"]), x["gap"], x["seed"]))
    styles = {}
    for idx, info in enumerate(ordered):
        seed = info["seed"]
        gap = info["gap"]
        color = PALETTE_15[idx % len(PALETTE_15)]
        marker = MARKERS_15[idx % len(MARKERS_15)]
        label = f"Δ={gap:.3f} ({seed[:8]})" if not np.isnan(gap) else f"seed {seed[:8]}"
        styles[seed] = {"color": color, "marker": marker, "label": label, "order": idx}
    return styles


def plot_group(
    n_qubits: int,
    stage: str,
    runs: list[dict],
    seed_styles: dict[str, dict],
    output_dir: Path,
) -> Path:
    runs_sorted = sorted(runs, key=lambda r: seed_styles[r["seed"]]["order"])
    target = TARGET_THRESHOLDS.get(stage)

    fig, ax = plt.subplots(figsize=(11.0, 6.2), dpi=200)

    all_times = []
    all_infs = []
    single_time_only = True
    restart_counts = set()

    run_idx = 0
    for run in runs_sorted:
        df = run["df"].copy()
        df["t_key"] = df["total_final_time"].round(8)
        counts = df.groupby("t_key").size()
        restart_counts.update(counts.tolist())
        if len(counts) > 1:
            single_time_only = False

        style = seed_styles[run["seed"]]

        if stage == "COARSE":
            agg = (
                df.groupby("t_key", as_index=False)
                .agg(
                    total_final_time=("total_final_time", "mean"),
                    final_infidelity=("final_infidelity", "min"),
                )
                .sort_values("total_final_time")
            )
            t_vals = agg["total_final_time"].to_numpy()
            y_vals = agg["final_infidelity"].to_numpy()
            if single_time_only:
                offset = (run_idx - (len(runs_sorted) - 1) / 2.0) * 0.08
                run_idx += 1
                # Show all restarts faintly behind the best marker when there is only 1 time point
                ax.scatter(
                    df["total_final_time"].to_numpy() + offset,
                    df["final_infidelity"].to_numpy(),
                    color=style["color"],
                    marker=style["marker"],
                    s=42,
                    alpha=0.35,
                    zorder=2,
                )
                ax.scatter(
                    t_vals + offset,
                    y_vals,
                    color=style["color"],
                    marker=style["marker"],
                    s=105,
                    edgecolors="black",
                    linewidths=0.7,
                    label=f"{style['label']} (n={len(df)})",
                    zorder=4,
                )
                all_infs.extend(df["final_infidelity"].to_numpy())
            else:
                ax.plot(
                    t_vals,
                    y_vals,
                    color=style["color"],
                    marker=style["marker"],
                    markersize=5.2,
                    linewidth=1.55,
                    alpha=0.88,
                    label=style["label"],
                    zorder=3,
                )
        else:
            df_s = df.sort_values("total_final_time")
            t_vals = df_s["total_final_time"].to_numpy()
            y_vals = df_s["final_infidelity"].to_numpy()
            ax.plot(
                t_vals,
                y_vals,
                color=style["color"],
                marker=style["marker"],
                markersize=5.2,
                linewidth=1.55,
                alpha=0.88,
                label=style["label"],
                zorder=3,
            )

        all_times.extend(t_vals)
        all_infs.extend(y_vals)

    ax.set_yscale("log")

    if target is not None:
        ax.axhline(
            target,
            color="black",
            linestyle="--",
            linewidth=1.1,
            alpha=0.75,
            label=f"Target ({target:.0e})",
            zorder=2,
        )
        all_infs.append(target)

    # Set clean y-limits spanning the plotted data (with modest decade padding)
    y_min = min(all_infs)
    y_max = max(all_infs)
    ax.set_ylim(y_min * 0.45, y_max * 2.2)

    if single_time_only:
        t0 = float(np.mean(all_times))
        ax.set_xlim(t0 - 0.5, t0 + 0.5)
    else:
        t_min, t_max = min(all_times), max(all_times)
        pad = 0.04 * (t_max - t_min)
        ax.set_xlim(t_min - pad, t_max + pad)

    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=12))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.35)
    ax.grid(True, which="minor", axis="y", linestyle=":", linewidth=0.4, alpha=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("Total evolution time", fontsize=11.5)
    ax.set_ylabel("Final infidelity (log scale)", fontsize=11.5)

    n_runs = len(runs_sorted)
    if stage == "COARSE":
        if single_time_only:
            subtitle = (
                f"{n_runs} runs (single time t = {all_times[0]:.2f}, offset slightly for visibility; "
                f"faded = all restarts, outlined = min)"
            )
        else:
            r_min, r_max = min(restart_counts), max(restart_counts)
            r_str = f"{r_min}" if r_min == r_max else f"{r_min}–{r_max}"
            subtitle = f"{n_runs} runs (best / min infidelity across {r_str} parallel restarts per time)"
    else:
        subtitle = f"{n_runs} runs" if n_runs == 15 else f"{n_runs} of 15 runs completed so far"

    ax.set_title(
        f"{n_qubits}-Qubit {stage}: Final Infidelity (log) vs Total Evolution Time\n{subtitle}",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    # Style only the main title bold and keep subtitle subtle by drawing two lines via text
    ax.set_title("")
    ax.text(
        0.5, 1.075,
        f"{n_qubits}-Qubit {stage}: Final Infidelity (log) vs Total Evolution Time",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=13.2,
        fontweight="bold",
    )
    ax.text(
        0.5, 1.025,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.8,
        color="#444444",
    )

    ax.legend(
        title="Run: gap Δ (seed)",
        title_fontsize=9.5,
        fontsize=8.3,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
        frameon=True,
        edgecolor="#cccccc",
    )

    fig.subplots_adjust(left=0.09, right=0.76, top=0.84, bottom=0.11)
    out_path = output_dir / f"{n_qubits}q_{stage}_log_infidelity_vs_time.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot log final infidelity vs total evolution time.")
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path(r"c:\Users\willi\OneDrive\Desktop\results\run 1 warmstart not through"),
        help="Folder containing optimization_summary_*.csv files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "run_1_warmstart_not_through",
        help="Output directory for PNG plots",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    grouped = load_runs(args.folder)
    if not grouped:
        raise SystemExit(f"No matching summary CSV files found in {args.folder}")

    qubits = sorted({q for q, _ in grouped})
    for q in qubits:
        seed_styles = build_seed_styles(grouped, q)
        for stage in ("FINE", "COARSE"):
            runs = grouped.get((q, stage), [])
            if not runs:
                print(f"SKIP {q}q {stage}: 0 files")
                continue
            out_path = plot_group(q, stage, runs, seed_styles, args.out)
            print(f"SAVED {q}q {stage} ({len(runs)} runs): {out_path}")


if __name__ == "__main__":
    main()
