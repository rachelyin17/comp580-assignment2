"""Summarise the four live configurations, then write tables and plots.

  baseline   Spartacus as is
  task       policy.py in front of the baseline agent
  content    Spartacus with content.py on its reading tools
  combined   policy.py in front of the content-reuse agent

All four are real runs made by run_agent.py on the same tasks (the first
TASKS_PER_DATASET of each dataset, in seq order). A task is included only once
all four configurations have a result for it. Time includes the MinHash lookup
and content-processing overhead.

Usage (from the comp580_assignment2 folder):
    python experiments/evaluate.py
"""
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import policy as P  # noqa: E402
from run_agent import DATASETS, dataset_dir, grade, incoming_tasks, load_json, load_verifier  # noqa: E402

REPO = os.path.join(ROOT, "Assignment2_COMP_580-main")
RESULTS = os.path.join(ROOT, "results")
CONFIGS = ["baseline", "task", "content", "combined"]
NAMES = {"baseline": "Baseline", "task": "Task reuse", "content": "Content reuse",
         "combined": "Both"}
COLORS = {"baseline": "#257de0", "task": "#f47230", "content": "#00b894", "combined": "#f2a600"}
METRICS = ["model_requests", "tool_calls", "input_tokens", "seconds"]
SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TASKS_PER_DATASET = None    # None = every incoming task (run_agent.py --limit 0);
                            # a number N = the first N by seq (run_agent.py --limit N)


def load_runs(pass_name, ds):
    folder = os.path.join(RESULTS, "runs", pass_name, ds)
    runs = {}
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            run = load_json(os.path.join(folder, name))
            runs[run["tid"]] = run
    return runs


def plain(runs, tasks):
    records = []
    for task in tasks:
        run = runs[task["tid"]]
        rec = {"tid": task["tid"], "passed": run["passed"], "reused": run.get("reused", False),
               "lookup_seconds": run.get("lookup_seconds", 0.0)}
        for k in METRICS:
            rec[k] = run[k]
        stats = run.get("content_stats") or {}
        rec["content_overhead"] = stats.get("overhead_seconds", 0.0)
        rec["content_diffed"] = stats.get("diffed", 0) + stats.get("exact", 0)
        rec["content_chars_saved"] = stats.get("chars_in", 0) - stats.get("chars_out", 0)
        records.append(rec)
    return records


def summarize(records):
    s = {"tasks": len(records), "passed": 0, "reused": 0, "lookup_seconds": 0.0}
    for k in METRICS:
        s[k] = 0
    for r in records:
        s["passed"] += r["passed"]
        s["reused"] += r["reused"]
        s["lookup_seconds"] += r["lookup_seconds"]
        for k in METRICS:
            s[k] += r[k]
    s["accuracy"] = 100.0 * s["passed"] / s["tasks"] if s["tasks"] else 0.0
    return s


def main():
    table = {}          # ds -> config -> summary
    thresholds = {}
    content_info = {}
    for ds in DATASETS:
        runs = {}
        for c in CONFIGS:
            runs[c] = load_runs(c, ds)
        tasks = []
        for t in incoming_tasks(dataset_dir(REPO, ds))[:TASKS_PER_DATASET]:
            complete = True
            for c in CONFIGS:
                if t["tid"] not in runs[c]:
                    complete = False
            if complete:
                tasks.append(t)
        if not tasks:
            continue
        records = {}
        table[ds] = {}
        for c in CONFIGS:
            records[c] = plain(runs[c], tasks)
            table[ds][c] = summarize(records[c])
        pol = P.new_policy(ds)
        P.load_history(pol, os.path.join(dataset_dir(REPO, ds), "env", "history.jsonl"))
        thresholds[ds] = pol["threshold"]
        overhead = 0.0
        diffed = 0
        saved = 0
        for r in records["combined"]:
            overhead += r["content_overhead"]
            diffed += r["content_diffed"]
            saved += r["content_chars_saved"]
        content_info[ds] = {"overhead_seconds": overhead, "outputs_reused": diffed,
                            "tokens_saved_in_outputs": saved // 4}

    total = {}
    for c in CONFIGS:
        agg = {"tasks": 0, "passed": 0, "reused": 0, "lookup_seconds": 0.0}
        for k in METRICS:
            agg[k] = 0
        for ds in table:
            for k in agg:
                agg[k] += table[ds][c][k]
        agg["accuracy"] = 100.0 * agg["passed"] / agg["tasks"] if agg["tasks"] else 0.0
        total[c] = agg

    write_tables(table, total, thresholds, content_info)
    plot_datasets(table)
    plot_tradeoff(total)
    plot_threshold_sweep(threshold_replay(), total)
    plot_overhead(table, content_info)
    print_summary(table, total)


def write_tables(table, total, thresholds, content_info):
    rows = []
    for ds in list(table) + ["ALL"]:
        for c in CONFIGS:
            s = total[c] if ds == "ALL" else table[ds][c]
            rows.append({"dataset": ds, "config": c, "tasks": s["tasks"],
                         "accuracy_pct": round(s["accuracy"], 1), "reused_tasks": s["reused"],
                         "model_requests": s["model_requests"], "tool_calls": s["tool_calls"],
                         "input_tokens": s["input_tokens"], "seconds": round(s["seconds"], 1),
                         "minhash_lookup_ms": round(1000 * s["lookup_seconds"], 1)})
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| Dataset | Config | Acc. % | Reused | Requests | Tool calls | Input tokens | Time (s) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| %s | %s | %.1f | %d | %d | %d | %s | %.0f |" % (
            r["dataset"], NAMES[r["config"]], r["accuracy_pct"], r["reused_tasks"],
            r["model_requests"], r["tool_calls"], format(r["input_tokens"], ","), r["seconds"]))
    with open(os.path.join(RESULTS, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"per_dataset": table, "total": total, "thresholds": thresholds,
                   "content": content_info}, f, indent=2)


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_datasets(table):
    """Input tokens per dataset, one bar per configuration."""
    datasets = list(table)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    width = 0.2
    for ax, metric, title in ((axes[0], "input_tokens", "Input tokens (millions)"),
                              (axes[1], "accuracy", "Task accuracy (%)")):
        for i, c in enumerate(CONFIGS):
            xs, ys = [], []
            for j, ds in enumerate(datasets):
                xs.append(j + (i - 1.5) * width)
                v = table[ds][c][metric]
                ys.append(v / 1e6 if metric == "input_tokens" else v)
            ax.bar(xs, ys, width * 0.9, color=COLORS[c], label=NAMES[c])
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets)
        ax.set_title(title, loc="left", color="#191919")
        style(ax)
    axes[1].set_ylim(0, 105)
    axes[0].legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "per_dataset.png"), dpi=160)
    plt.close(fig)


def plot_tradeoff(total):
    """Efficiency vs correctness, all 8 datasets together."""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    base = total["baseline"]["input_tokens"]
    for c in CONFIGS:
        x = 100.0 * total[c]["input_tokens"] / base
        y = total[c]["accuracy"]
        ax.scatter([x], [y], s=90, color=COLORS[c], edgecolor="white", linewidth=2, zorder=3)
        offset = {"task": (0, -18), "combined": (0, -18)}.get(c, (8, 6))
        align = "center" if c in ("task", "combined") else "left"
        ax.annotate(NAMES[c], (x, y), textcoords="offset points", xytext=offset, ha=align,
                    color="#191919")
    ax.margins(x=0.12, y=0.15)
    ax.set_xlabel("Input tokens, % of baseline", color="#666666")
    ax.set_ylabel("Task accuracy (%)", color="#666666")
    ax.set_title("Efficiency vs correctness (8 datasets)", loc="left", color="#191919")
    style(ax)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "tradeoff.png"), dpi=160)
    plt.close(fig)


def replay(threshold):
    """Stream the same live tasks through policy.py at one fixed threshold
    (None = calibrated per dataset). A reused task is graded by verify.py and
    costs nothing; any other task keeps its real baseline agent run, and its
    answer is indexed only if it passed, exactly as in the live task pass."""
    out = {"reused": 0, "correct_reuse": 0, "wrong_reuse": 0, "passed": 0, "tasks": 0,
           "input_tokens": 0, "model_requests": 0}
    for ds in DATASETS:
        runs = load_runs("baseline", ds)
        tasks = []
        for t in incoming_tasks(dataset_dir(REPO, ds))[:TASKS_PER_DATASET]:
            if t["tid"] in runs:
                tasks.append(t)
        if not tasks:
            continue
        verifier = load_verifier(dataset_dir(REPO, ds))
        pol = P.new_policy(ds, threshold)
        P.load_history(pol, os.path.join(dataset_dir(REPO, ds), "env", "history.jsonl"))
        for task in tasks:
            out["tasks"] += 1
            d = P.decide(pol, task)
            if d["reuse"]:
                ok = grade(verifier, task["tid"], d["answer"])
                out["reused"] += 1
                out["correct_reuse"] += ok
                out["wrong_reuse"] += not ok
                out["passed"] += ok
                continue
            run = runs[task["tid"]]
            out["passed"] += run["passed"]
            out["input_tokens"] += run["input_tokens"]
            out["model_requests"] += run["model_requests"]
            P.record_result(pol, task, run["answer"], run["passed"])
    out["accuracy"] = 100.0 * out["passed"] / out["tasks"]
    return out


def threshold_replay():
    sweep = []
    for t in SWEEP:
        r = replay(t)
        r["threshold"] = t
        sweep.append(r)
    calibrated = replay(None)
    with open(os.path.join(RESULTS, "threshold_replay.json"), "w", encoding="utf-8") as f:
        json.dump({"sweep": sweep, "calibrated": calibrated}, f, indent=2)
    return {"sweep": sweep, "calibrated": calibrated}


def plot_threshold_sweep(result, total):
    """Impact of the similarity threshold on the 80 live tasks (replayed)."""
    sweep, cal = result["sweep"], result["calibrated"]
    base_tokens = total["baseline"]["input_tokens"]
    xs = [s["threshold"] for s in sweep]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    ax = axes[0]
    ax.plot(xs, [s["correct_reuse"] for s in sweep], color="#257de0", linewidth=2, marker="o",
            markersize=5, label="correct reuses")
    ax.plot(xs, [s["wrong_reuse"] for s in sweep], color="#ec4647", linewidth=2, marker="o",
            markersize=5, label="wrong reuses")
    ax.axhline(cal["correct_reuse"], color="#257de0", linestyle="--", linewidth=1)
    ax.set_title("Reused tasks (of %d)" % cal["tasks"], loc="left", color="#191919")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    ax.plot(xs, [s["accuracy"] for s in sweep], color="#191919", linewidth=2, marker="o",
            markersize=5)
    ax.axhline(cal["accuracy"], color="#999999", linestyle="--", linewidth=1)
    ax.axhline(total["baseline"]["accuracy"], color="#257de0", linestyle=":", linewidth=1.5)
    ax.text(1.0, total["baseline"]["accuracy"] + 0.12, "baseline agent", color="#257de0",
            ha="right", fontsize=9)
    ax.set_title("Task accuracy (%)", loc="left", color="#191919")

    ax = axes[2]
    ax.plot(xs, [100.0 * s["input_tokens"] / base_tokens for s in sweep], color="#191919",
            linewidth=2, marker="o", markersize=5)
    ax.axhline(100.0 * cal["input_tokens"] / base_tokens, color="#999999", linestyle="--",
               linewidth=1)
    ax.set_title("Input tokens, % of baseline", loc="left", color="#191919")

    for ax in axes:
        ax.set_xlabel("similarity threshold (same for every dataset)", color="#666666")
        style(ax)
    fig.text(0.5, -0.02, "dashed line = calibrated threshold per dataset (tickets 0.66, bugs 0.29, "
             "others 0)", ha="center", color="#666666", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "threshold_sweep.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_overhead(table, content_info):
    """MinHash overhead (lookup + content processing) vs agent time saved."""
    datasets = list(table)
    overhead, saved = [], []
    for ds in datasets:
        o = table[ds]["combined"]["lookup_seconds"] + content_info[ds]["overhead_seconds"]
        overhead.append(o)
        saved.append(table[ds]["baseline"]["seconds"] - table[ds]["combined"]["seconds"])
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = range(len(datasets))
    ax.bar([x - 0.2 for x in xs], overhead, 0.36, color="#6a4ce2", label="MinHash overhead (s)")
    ax.bar([x + 0.2 for x in xs], saved, 0.36, color="#00b894",
           label="Agent time saved (s); below 0 = slower than baseline")
    ax.axhline(0, color="#bbbbbb", linewidth=0.8)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(datasets)
    ax.set_title("Computational overhead vs time saved (Both vs Baseline)", loc="left",
                 color="#191919")
    style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "overhead.png"), dpi=160)
    plt.close(fig)


def print_summary(table, total):
    print("%-10s %-9s %6s %6s %8s %7s %11s %8s" % ("dataset", "config", "acc%", "reused",
                                                  "requests", "tools", "in_tokens", "secs"))
    for ds in list(table) + ["ALL"]:
        for c in CONFIGS:
            s = total[c] if ds == "ALL" else table[ds][c]
            print("%-10s %-9s %6.1f %6d %8d %7d %11d %8.0f" % (
                ds, c, s["accuracy"], s["reused"], s["model_requests"], s["tool_calls"],
                s["input_tokens"], s["seconds"]))


if __name__ == "__main__":
    start = time.perf_counter()
    main()
    print("evaluate.py took %.1f s" % (time.perf_counter() - start))
