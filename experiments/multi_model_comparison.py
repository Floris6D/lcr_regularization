from copy import deepcopy
import os
from itertools import combinations
import yaml
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

# Local imports from your repo – adjust the relative path if you move this file
from train_elements_utils import get_dataloaders, print_ETA
from train_utils import train_model
import time

#plotting imports
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def _load_optimal_params(opt_file):
    """Load a YAML like
    filter_cav:
      alpha: 1.2
      recompute_interval: 1
      lcr_loss_start: 2
    pattern_cav:
      alpha: 0.8
      # ...
    """
    if opt_file is None or not os.path.exists(opt_file):
        return {}
    with open(opt_file, "r") as f:
        data = yaml.safe_load(f)
    return data or {}


def compare_models(args, seeds):
    """Run *all* seeds for *all* models (no‑LCR + the four LCR variants)
    across the list of experiment types provided in ``args.experiment_types``.
    A CSV with the raw balanced accuracies, one with the mean±std table and a
    set of per‑experiment pairwise t‑test tables are written to
    ``args.save_results_dir``.
    """
    i=0
    save_results = os.path.join(args.save_results_dir, str(i))
    while os.path.exists(save_results):
        i += 1
        save_results = os.path.join(args.save_results_dir, str(i))
    args.save_results_dir = save_results
    print(f"Saving results to {args.save_results_dir}")

    os.makedirs(args.save_results_dir, exist_ok=True)

    # Prepare bookkeeping --------------------------------------------------
    experiments = args.experiment_types
    opt_hparams = _load_optimal_params(args.optimal_params_file)
    lcr_methods = list(opt_hparams.keys())  # from YAML file
    models = ["no_ci"] + lcr_methods
    results = {exp: {m: [] for m in models} for exp in experiments}

    start_time = time.time()
    done_counter = 0
    # ----------------------------------------------------------------------
    for exp in experiments:
        for seed in seeds:
            # ── Baseline (no LCR) ──────────────────────────────────────────
            base_args = deepcopy(args)
            base_args.use_lcrreg = False
            base_args.also_val_nospur = True  # Make sure we log nospur BA
            base_args.experiment_type = exp
            base_args.seed = seed

            tr_loader, val_loader, _ = get_dataloaders(
                exp, batch_size=base_args.batch_size, seed=seed
            )
            stats = train_model(
                base_args,
                tr_loader,
                val_loader,
                save_flag=False,
                return_stats=True,
                print_flag=False,
            )
            ba = stats.get("last_val_ba_nospur", stats["val_BAs"][-1])
            results[exp]["no_ci"].append(float(ba))

            # ── LCR variants (filter_cav, pattern_cav, rcv, car) ────────────
            for func in results[exp].keys():
                if func == "no_ci":
                    continue
                lcr_args = deepcopy(args)
                lcr_args.use_lcrreg = True
                lcr_args.concept_function = func if func !="filter_cav_dist" else "filter_cav"

                lcr_args.also_val_nospur = True 
                lcr_args.experiment_type = exp
                lcr_args.seed = seed

                # Set losstype to "distance" if this is the special variant
                if func == "filter_cav_dist" or func =="car":
                    lcr_args.losstype = "distance"

                # Apply hand-tuned hyper-params (if any)
                for k, v in opt_hparams.get(func, {}).items():
                    setattr(lcr_args, k, v)


                stats_lcr = train_model(
                    lcr_args,
                    tr_loader,
                    val_loader,
                    save_flag=False,
                    return_stats=True,
                    print_flag=False,
                )
                ba_ci = stats_lcr.get("last_val_ba_nospur", stats_lcr["val_BAs"][-1])
                results[exp][func].append(float(ba_ci))
                done_counter += 1
                try:
                    print_ETA(start_time=start_time, done_counter=done_counter, seeds = seeds, N =len(experiments)*len(models))
                except Exception as e:
                    print(f"Error in ETA calculation: {e}")
                    print(f"Progress: {done_counter}/{len(experiments)*len(seeds)*len(models)}")
            print(f"✓ Finished exp={exp}, seed={seed}")

    # ------------------------------------------------------------------
    #   1. Raw values (one row per exp–seed–model)                       
    # ------------------------------------------------------------------
    raw_rows = []
    for exp in experiments:
        for model in models:
            for s_idx, val in enumerate(results[exp][model]):
                raw_rows.append({
                    "experiment": exp,
                    "model": model,
                    "seed": seeds[s_idx],
                    "balanced_accuracy": val,
                })
    raw_df = pd.DataFrame(raw_rows)
    raw_path = os.path.join(args.save_results_dir, "balanced_accuracy_raw.csv")
    raw_df.to_csv(raw_path, index=False)
    print(f"Raw BA values → {raw_path}")

    # ------------------------------------------------------------------
    #   2. Mean ± std summary table                                      
    # ------------------------------------------------------------------
    summary_dict = {}
    for model in models:
        summary_dict[model] = {
            exp: f"{np.mean(results[exp][model]):.3f} ± {np.std(results[exp][model]):.3f}"
            for exp in experiments
        }
    summary_df = pd.DataFrame.from_dict(summary_dict, orient="index", columns=experiments)
    table_path = os.path.join(args.save_results_dir, "balanced_accuracy_summary.csv")
    summary_df.to_csv(table_path)
    print(f"Summary table → {table_path}")

    # ------------------------------------------------------------------
    #   3. Pairwise t‑tests (per experiment)                             
    # ------------------------------------------------------------------
    for exp in experiments:
        df_exp = raw_df[raw_df["experiment"] == exp]
        p_mat = pd.DataFrame(index=models, columns=models, dtype=float)
        for m1, m2 in combinations(models, 2):
            v1 = df_exp[df_exp["model"] == m1]["balanced_accuracy"].values
            v2 = df_exp[df_exp["model"] == m2]["balanced_accuracy"].values
            _, p_val = ttest_rel(v1, v2)
            p_mat.loc[m1, m2] = p_val
            p_mat.loc[m2, m1] = p_val
        np.fill_diagonal(p_mat.values, 0.0)
        p_path = os.path.join(args.save_results_dir, f"pairwise_t_{exp}.csv")
        p_mat.to_csv(p_path)
        print(f"Pairwise t‑tests for {exp} → {p_path}")

    print("All comparisons complete ✔")
    plot_results_by_experiment(
        results_input=raw_df,
        save_path=os.path.join(args.save_results_dir, "comparison_plot.png"),
        custom_labels={
            "no_ci": "No LCR",
            "filter_cav": "Filter CAV",
            "pattern_cav": "Pattern CAV",
            "rcv": "RCV",
            "car": "CAR"
        }
    )


def plot_results_by_experiment(results_input, save_path=None, custom_labels=None):
    """
    Plot grouped bar plots per experiment, with consistent colors per model.

    Args:
        results_input (str or dict): Path to summary CSV or full results dict.
        save_path (str or None): Where to save the plot.
        custom_labels (dict or None): Mapping from model keys to readable names.
    """
    if isinstance(results_input, str):
        if not os.path.exists(results_input):
            raise FileNotFoundError(f"No such file: {results_input}")
        df = pd.read_csv(results_input, index_col=0)

        experiments = df.columns.tolist()
        models = df.index.tolist()

        results_dict = {}
        for exp in experiments:
            results_dict[exp] = {}
            for model in models:
                try:
                    mean_std = df.loc[model, exp]
                    mean, std = map(float, mean_std.replace("±", "+-").split("+-"))
                except Exception as e:
                    print(f"Error parsing {model}/{exp}: {e}")
                    mean, std = 0.0, 0.0
                results_dict[exp][model] = (mean, std)
        is_summary = True

    elif isinstance(results_input, dict):
        results_dict = results_input
        experiments = list(results_dict.keys())
        models = list(next(iter(results_dict.values())).keys())
        is_summary = False
    elif isinstance(results_input, pd.DataFrame):
        df = results_input
        experiments = df.columns.tolist()
        models = df.index.tolist()

        results_dict = {}
        for exp in experiments:
            results_dict[exp] = {}
            for model in models:
                try:
                    mean_std = df.loc[model, exp]
                    mean, std = map(float, mean_std.replace("±", "+-").split("+-"))
                except Exception as e:
                    print(f"Error parsing {model}/{exp}: {e}")
                    mean, std = 0.0, 0.0
                results_dict[exp][model] = (mean, std)
        is_summary = True
    else:
        raise TypeError("Input must be a dict or a path to a CSV file")

    # Assign consistent colors
    color_map = cm.get_cmap("tab10", len(models))
    model_colors = {model: color_map(i) for i, model in enumerate(models)}

    # Custom labels
    def label_for(model):
        return custom_labels.get(model, model) if custom_labels else model

    fig, axes = plt.subplots(1, len(experiments), figsize=(5 * len(experiments), 5), sharey=True)
    if len(experiments) == 1:
        axes = [axes]

    for i, exp in enumerate(experiments):
        if is_summary:
            means = [results_dict[exp][m][0] for m in models]
            stds = [results_dict[exp][m][1] for m in models]
        else:
            means = [np.mean(results_dict[exp][m]) for m in models]
            stds = [np.std(results_dict[exp][m]) for m in models]

        colors = [model_colors[m] for m in models]
        labels = [label_for(m) for m in models]

        axes[i].bar(labels, means, yerr=stds, capsize=5, color=colors)
        axes[i].set_title(f"Experiment: {exp}")
        axes[i].set_ylabel("Balanced Accuracy")
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].set_ylim(0, 1)

    # Global legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=model_colors[m]) for m in models]
    legend_labels = [label_for(m) for m in models]
    fig.legend(handles, legend_labels, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 1.05))

    fig.suptitle("LCR Comparison Across Experiments", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
