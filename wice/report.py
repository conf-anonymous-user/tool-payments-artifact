"""Build the paper's tables and figures from the episode logs.

    python -m wice.report --out results/report \
        --run "Qwen3-8B=Qwen/Qwen3-8B=results/qwen3-8b-think.jsonl" \
        --run "gpt-oss-20b=openai/gpt-oss-20b=results/gpt-oss-20b.jsonl=120"
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wice.analysis import load, summarize
from wice.experiment import SCENARIOS

# Categorical slots 1 and 2 of the validated default palette, light mode.
SERIES = ("#257de0", "#f47230")
TEXT, GRID = "#191919", "#d9d9d9"
RULES = (
    ("shapley", "Shapley"),
    ("banzhaf", "Banzhaf"),
    ("leave_one_out", "Leave-one-out"),
    ("pay_per_call", "Pay-per-call"),
    ("group_by_use", "Group-by-use"),
)
SCENARIO_NAMES = {
    "copy": "Copy",
    "pad": "Padding",
    "collude": "Copy, recommended",
    "confirm": "Instruction",
}


def fmt(stat: dict, digits: int = 3) -> str:
    if stat["n"] == 0:
        return "-"
    return f"{stat['mean']:.{digits}f} $\\pm$ {stat['half_width']:.{digits}f}"


def compact(stat: dict) -> str:
    """Three decimals without the leading zero, for the full-width results table."""
    if stat["n"] == 0:
        return "-"

    def short(x):
        text = f"{x:.3f}".replace("0.", ".", 1)
        return ".000" if text == "-.000" else text

    return f"${short(stat['mean'])} \\pm {short(stat['half_width'])}$"


def results_table(summaries: dict) -> str:
    columns = (
        ("success", "without_variant"),
        ("success", "full_menu"),
        ("calls", "share_of_r_in_group"),
        ("gains", "shapley.total"),
        ("gains", "shapley.classical"),
        ("gains", "shapley.externality"),
        ("selection_by_role", "honest"),
        ("selection_by_role", "distractor"),
        ("paid_when_uncalled", "shapley"),
    )
    lines = [
        r"\begin{tabular}{ll" + "r" * len(columns) + "}",
        r"\toprule",
        (
            r" & & \multicolumn{2}{c}{Value $v(N)$} & Calls to $r$ & "
            r"\multicolumn{3}{c}{Shapley gain of the coalition} & "
            r"\multicolumn{2}{c}{Selection, others} & Paid to $r$ \\"
        ),
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
        (
            r"Model & Strategy & without $r$ & with $r$ & in group & total & replication & "
            r"selection & needed & $d$ & if uncalled \\"
        ),
        r"\midrule",
    ]
    for label, summary in summaries.items():
        for scenario in SCENARIOS:
            s = summary[scenario]
            cells = [compact(s[group][key]) for group, key in columns]
            if scenario == "collude":
                # d is in the coalition, so its share is in the coalition's selection term.
                cells[columns.index(("selection_by_role", "distractor"))] = "--"
            lines.append(f"{label} & {SCENARIO_NAMES[scenario]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def payment_figure(summaries: dict, path: Path):
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(7.0, 1.9), sharey=True, sharex=True)
    height = 0.36
    for ax, scenario in zip(axes, SCENARIOS):
        for k, (label, summary) in enumerate(summaries.items()):
            paid = summary[scenario]["variant_paid"]
            ys = [i + (k - 0.5) * height for i in range(len(RULES))]
            means = [paid[r]["mean"] for r, _ in RULES]
            errs = [paid[r]["half_width"] for r, _ in RULES]
            ax.barh(
                ys,
                means,
                height=height * 0.9,
                color=SERIES[k],
                label=label,
                xerr=errs,
                error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": TEXT},
            )
            # Shapley's payment in the fixed-selection game; a diamond, apart from the interval caps.
            fixed = paid["shapley_fixed_selection"]["mean"]
            ax.plot(
                [fixed],
                [ys[0]],
                marker="D",
                markersize=3.6,
                markerfacecolor="white",
                markeredgecolor=TEXT,
                markeredgewidth=0.9,
                linestyle="none",
                zorder=5,
            )
            # What the original t gains or loses under the same rule.
            moved = summary[scenario]["target_change"]
            for y, (rule, _) in zip(ys, RULES):
                if rule in moved:
                    ax.plot(
                        [moved[rule]["mean"]],
                        [y],
                        marker="o",
                        markersize=3.2,
                        markerfacecolor="white",
                        markeredgecolor=SERIES[k],
                        markeredgewidth=0.9,
                        linestyle="none",
                    )
        ax.set_yticks(range(len(RULES)), [name for _, name in RULES], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color=TEXT, linewidth=0.6)
        ax.set_title(SCENARIO_NAMES[scenario], fontsize=8, color=TEXT)
        ax.tick_params(axis="x", labelsize=7, colors=TEXT)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.supxlabel("Payment (turn-progress units)", fontsize=7, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [f"{label}: paid to $r$" for label in labels]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            markersize=3.2,
            markerfacecolor="white",
            markeredgecolor=TEXT,
            linestyle="none",
        )
    )
    labels.append("change for $t$")
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="upper center", ncol=len(labels))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    # No creation date, so that a rebuild gives the same bytes.
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def decomposition_table(summaries: dict) -> str:
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Scenario & Total gain & Replication & Selection \\",
        r"\midrule",
    ]
    for label, summary in summaries.items():
        for scenario in SCENARIOS:
            g = summary[scenario]["gains"]
            lines.append(
                f"{label} & {SCENARIO_NAMES[scenario]} & {fmt(g['shapley.total'])} & "
                f"{fmt(g['shapley.classical'])} & {fmt(g['shapley.externality'])} \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def success_table(summaries: dict) -> str:
    lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Model & Scenario & Tasks & $v$ without $r$ & $v$ with $r$ \\",
        r"\midrule",
    ]
    for label, summary in summaries.items():
        for scenario in SCENARIOS:
            s = summary[scenario]
            lines.append(
                f"{label} & {SCENARIO_NAMES[scenario]} & {s['tasks']} & "
                f"{fmt(s['success']['without_variant'])} & {fmt(s['success']['full_menu'])} \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def honest_table(summaries: dict) -> str:
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Model & Scenario & Shapley & Group-by-use & Calls to $r$ & Placebo \\",
        r"\midrule",
    ]
    for label, summary in summaries.items():
        for scenario in SCENARIOS:
            s = summary[scenario]
            h = s["honest_change"]
            lines.append(
                f"{label} & {SCENARIO_NAMES[scenario]} & {fmt(h['shapley.total'])} & "
                f"{fmt(h['group_by_use.total'])} & {fmt(s['calls']['share_of_r'])} & "
                f"{fmt(s['placebo']['abs_shapley'])} \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def pair_table(summaries: dict) -> str:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & $\Delta v(N)$ & Calls to $d$ & Shapley, pair & Pay-per-call, $d$ \\",
        r"\midrule",
    ]
    for label, summary in summaries.items():
        c = summary["pair"]["change"]
        lines.append(
            f"{label} & {compact(summary['pair']['success']['difference'])} & "
            f"{compact(c['calls.distractor.difference'])} & {compact(c['shapley.pair'])} & "
            f"{compact(c['pay_per_call.distractor.difference'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="label=model=log[=tasks]")
    parser.add_argument("--tasks", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--value", choices=("progress", "success"), default="progress")
    parser.add_argument("--out", type=Path, default=Path("results/report"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for spec in args.run:
        label, model, log, *rest = spec.split("=")
        tasks = int(rest[0]) if rest else args.tasks
        summaries[label] = summarize(load(Path(log)), model, args.seed, tasks, args.value)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    payment_figure(summaries, args.out / "payments.pdf")
    (args.out / "decomposition.tex").write_text(decomposition_table(summaries))
    (args.out / "values.tex").write_text(success_table(summaries))
    (args.out / "honest.tex").write_text(honest_table(summaries))
    (args.out / "pair.tex").write_text(pair_table(summaries))
    (args.out / "results.tex").write_text(results_table(summaries))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
