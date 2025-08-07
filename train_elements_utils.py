import os
import gc
import yaml
import torch
import numpy as np
import pandas as pd
from time import time
from itertools import product
from collections import defaultdict
from lcr.elements.get_loaders import get_dataloaders
from train_utils import train_model, train_model_in_stages
from experiments.train_models import main_single

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import pickle


import copy
import random
from scipy.stats import ttest_rel


### Hypertuning functions
def hypertune_standard(args, seeds):
    alphas, cav_recomps, cav_starts = args.alphas, args.cav_recomps, args.cav_starts
    combinations = list(product(alphas, cav_recomps, cav_starts))
    N = len(combinations)
    print(f"Hypertuning standard with {N} combinations, times {len(seeds)} seeds")
    done_counter = 0
    
    tracker = {}
    save_dir = os.path.join(args.save_dir, f"hypertune_standard")
    i=0
    while os.path.exists(save_dir):
       i+=1 
       save_dir = os.path.join(args.save_dir, f"hypertune_standard_{i}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"Saving to {save_dir}")
    #Save arguments as yml file to save dir
    with open(os.path.join(save_dir, "args.yml"), "w") as f:
        yaml.dump(vars(args), f)
    
    start_time = time()
    for seed in seeds:
        tracker[seed] = {}
        for alpha, cav_recomp, cav_start in combinations:
            print(f"Hypertuning standard with alpha: {alpha}, cav_recomp: {cav_recomp}, cav_start: {cav_start}")
            args.alpha = alpha
            args.recompute_interval = cav_recomp
            args.lcr_loss_start = cav_start
            args.seed = seed
            
            args.save_dir = os.path.join(save_dir, f"alpha_{alpha}_cav_recomp_{cav_recomp}_cav_start_{cav_start}_seed_{seed}")
            os.makedirs(args.save_dir, exist_ok=True)
            with open(os.path.join(args.save_dir, "args.yml"), "w") as f:
                yaml.dump(vars(args), f)
            train_loader, val_loader, test_loader = get_dataloaders(args.experiment_type, batch_size = args.batch_size, seed=seed)
            stats = train_model(args, train_loader, val_loader, save_flag=False, return_stats=True, print_flag=False)
            print(f"Best val BA (no spur): {stats['best_val_ba_nospur']*100:.2f}, last val BA (no spur): {stats['last_val_ba_nospur']*100:.2f}")
            tracker[seed][(alpha, cav_recomp, cav_start)] = stats
            done_counter += 1
            print_ETA(start_time, done_counter, seeds, N) 
            gc.collect()
            torch.cuda.empty_cache()
    print("Hypertuning standard done")
    #saving the tracker to a file
    with open(os.path.join(args.save_dir, "tracker.pkl"), "wb") as f:
        pickle.dump(tracker, f)

    #print params for both best best_val_ba_nospur and last_val_ba_nospur
    print_best_params(tracker)
    # Check if only one parameter is varied, if so, plot the effects
    lenghts = [len(k) for k in (alphas, cav_recomps, cav_starts)]
    if sum((l==1 for l in lenghts))==2:
        only_plot_one = True
    else:
        only_plot_one = False

    plot_param_effects(tracker, save_dir =  os.path.join(save_dir, "plots"), param_labels=["alpha", "cav_recomp", "cav_start"], also_plot_best=not only_plot_one)

# Training functions
def train_elements(args, print_flag=False):
    # Managing save dir
    if args.model_name not in args.save_dir:
        args.save_dir = os.path.join(args.save_dir, args.model_name)
    if args.model_tag is not None:
        args.save_dir = os.path.join(args.save_dir, args.model_tag)

    i=1	
    save_dir = args.save_dir
    while os.path.exists(save_dir):
        save_dir = os.path.join(args.save_dir, f"_{i}")
        i+=1
    args.save_dir = save_dir
    print(f"Saving to {args.save_dir}")
    os.makedirs(args.save_dir, exist_ok=True)

    # Get dataloaders
    train_loader, val_loader, test_loader = get_dataloaders(args.experiment_type, batch_size = args.batch_size, seed=args.seed)
    
    main_single(args, loaders=(train_loader, val_loader, test_loader), test=False, print_flag=print_flag)

def get_vanilla_scores(args, seeds):
    args.use_lcrreg = False
    assert not args.use_lcrreg, "Vanilla scores should not use LCR loss"
    save_dir = os.path.join(args.save_dir, "vanilla_scores")
    i=0
    while os.path.exists(save_dir):
         i+=1 
         save_dir = os.path.join(args.save_dir, f"vanilla_scores_{i}")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "args.yml"), "w") as f:
        yaml.dump(vars(args), f)
    
    tracker = {}
    for seed in seeds:
        print(f"Seed: {seed}")
        args.save_dir = os.path.join(save_dir, f"seed_{seed}")
        os.makedirs(args.save_dir, exist_ok=True)
        train_loader, val_loader, test_loader = get_dataloaders(args.experiment_type, batch_size = args.batch_size, seed=seed)
        stats = train_model(args, train_loader, val_loader, save_flag=False, return_stats=True, print_flag=False)
        tracker[seed] = stats
        print(f"Best val BA (no spur): {stats['best_val_ba_nospur']}, last val BA (no spur): {stats['last_val_ba_nospur']}")
    
    #saving the tracker to a file
    with open(os.path.join(save_dir, "tracker.yml"), "w") as f:
        yaml.dump(tracker, f)
    
    avg_stats = {}
    for key in tracker[seeds[0]].keys():
        values = [tracker[seed][key] for seed in seeds]
        try:
            avg_stats[key] = {"mean": float(np.mean(values)),
                            "std": float(np.std(values))}
        except TypeError:
            continue
    for key in avg_stats.keys():
        print(f"{key}: {avg_stats[key]['mean']} +/- {avg_stats[key]['std']}")

def run_comparison(args, seeds):
    """
    Run training/evaluation with and without LCR loss across multiple seeds,
    and compare using paired statistical test.

    Parameters:
    - args: argparse.Namespace or similar object with model configuration.
    - seeds: list of int, random seeds to use.
    - train_and_evaluate_model: function(args) -> dict with metric 'last_val_ba_nospur'

    Returns:
    - metrics_with_ci: list of floats
    - metrics_without_ci: list of floats
    - t_stat: float
    - p_value: float
    """
    args.save_dir = os.path.join(args.save_dir, f"{args.challenger_names[0]}_vs_{args.challenger_names[1]}")
    i=1
    save_dir = args.save_dir
    while os.path.exists(save_dir):
        save_dir = os.path.join(args.save_dir, f"{i}")
        i+=1
    args.save_dir = save_dir
    metrics_m0 = []
    metrics_m1 = []
    for i, seed in enumerate(seeds):
        print(f"Running seed {seed} -- {i+1}/{len(seeds)}")
        # Get dataloaders
        train_loader, val_loader, test_loader = get_dataloaders(args.experiment_type, batch_size = args.batch_size, seed=seed)
        # Set random seed globally if needed
        random.seed(seed)
        np.random.seed(seed)
        # Deepcopy args to isolate each run
        args_lcr = copy.deepcopy(args)
        args_lcr.seed = seed
        result_m0 = train_model(args_lcr, train_loader, val_loader, save_flag=False, return_stats=True, print_flag=False, test_loader=test_loader, return_only_metric=True)
        metrics_m0.append(result_m0['last_val_ba_nospur'])
        print(f"With args {args.challenger_names[0]}: {result_m0['last_val_ba_nospur']}")
        challenger_args = copy.deepcopy(args)
        challenger_args.seed = seed
        
        for a in args.challenger_args:
            # set args a in challenger_args
            arg_name, args_value = a.split("=")[0], a.split("=")[1]
            if args_value == "True": args_value = True
            elif args_value == "False": args_value = False
            elif args_value == "None": args_value = None
            elif args_value.isdigit(): args_value = int(args_value)
            elif args_value.replace('.', '', 1).isdigit(): args_value = float(args_value)
            else: args_value = str(args_value)
            if hasattr(challenger_args, arg_name):
                setattr(challenger_args, arg_name, args_value)
                print(f"Setting {arg_name} to {args_value} (type: {type(args_value)})")
            else:
                raise ValueError(f"Argument {arg_name} not found in args")
        result_m1 = train_model(challenger_args, train_loader, val_loader, save_flag=False, return_stats=True, print_flag=False, test_loader=test_loader)
        metrics_m1.append(result_m1['last_val_ba_nospur'])
        print(f"With args {args.challenger_names[1]}: {result_m1['last_val_ba_nospur']}\n ----------------------")

    # turn it into percentages
    metrics_m0 = [m * 100 for m in metrics_m0]
    metrics_m1 = [m * 100 for m in metrics_m1]
    # Paired t-test
    t_stat, p_two_sided = ttest_rel(metrics_m0, metrics_m1)

    # one-sided: H1 is LCR > noLCR
    if t_stat > 0:
        p_one_sided = p_two_sided / 2
    else:
        p_one_sided = 1 - (1 - p_two_sided / 2)
    print(f"Two-sided p-value ({args.challenger_names[0]} =/= {args.challenger_names[1]}): {p_two_sided:.4f}")
    print(f"One-sided p-value ({args.challenger_names[0]} > {args.challenger_names[1]}): {p_one_sided:.4f}")
    # Compute stats
    mean_m0 = np.mean(metrics_m0)
    std_m0 = np.std(metrics_m0)
    mean_m1 = np.mean(metrics_m1)
    std_m1 = np.std(metrics_m1)
    #figure
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = cm.get_cmap('RdYlGn')  # Red to Yellow to Green
    #make vmin the max differencce
    diff = np.array(metrics_m0) - np.array(metrics_m1)
    max_diff = np.max(np.abs(diff))
    norm = mcolors.Normalize(vmin=-max_diff, vmax=max_diff)
    for i in range(len(seeds)):
        diff = metrics_m0[i] - metrics_m1[i]
        ax.plot([0, 1], [metrics_m0[i], metrics_m1[i]], color = cmap(norm(diff)), alpha=0.8)
        ax.scatter([0], [metrics_m0[i]], color=cmap(norm(diff)), edgecolor='black', zorder=5)
        ax.scatter([1], [metrics_m1[i]], color=cmap(norm(diff)), edgecolor='black', zorder=5)
 
    ax.errorbar(-0.1, mean_m0, yerr=std_m0, fmt='o', color='black', capsize=5, label='Mean ±1 STD', markersize=10, markeredgewidth=2)
    ax.errorbar(1.1, mean_m1, yerr=std_m1, fmt='o', color='black', capsize=5, markersize=10, markeredgewidth=2)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(args.challenger_names)

    ax.set_ylabel('Ballanced Accuracy (+/- STD)')
    ax.set_title(f'Effect evaluated per Seed p ={p_two_sided:.4f}')
    # Add colorbar to indicate improvement
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # Required for matplotlib < 3.1
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label('Difference')
    fig.tight_layout()
    #save figure
    plt.savefig(os.path.join(args.save_dir, "lcr_comparison.png"))
    print(f"Figure saved to {os.path.join(args.save_dir, 'lcr_comparison.png')}")
    df= pd.DataFrame({
        "metrics_with_ci": metrics_m0,
        "metrics_without_ci": metrics_m1,
        "diff": np.array(metrics_m0) - np.array(metrics_m1),
        "seed": seeds
    }).to_csv(os.path.join(args.save_dir, "lcr_comparison.csv"), index=False)
    return metrics_m0, metrics_m1, t_stat, p_one_sided


def run_multiple_seeds(args, seeds):
    save_dir = os.path.join(args.save_dir, args.model_tag)
    i=0
    while os.path.exists(save_dir):
         i+=1 
         save_dir = os.path.join(args.save_dir, f"{args.model_tag}_{i}")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "args.yml"), "w") as f:
        yaml.dump(vars(args), f)
    
    tracker = {}
    for seed in seeds:
        print(f"Seed: {seed}")
        args.save_dir = os.path.join(save_dir, f"seed_{seed}")
        os.makedirs(args.save_dir, exist_ok=True)
        train_loader, val_loader, test_loader = get_dataloaders(args.experiment_type, batch_size = args.batch_size, seed=seed)
        stats = train_model(args, train_loader, val_loader, save_flag=False, return_stats=True, print_flag=False)
        tracker[seed] = stats
        print(f"Best val BA (no spur): {stats['best_val_ba_nospur']}, last val BA (no spur): {stats['last_val_ba_nospur']}")
    
    #saving the tracker to a file
    with open(os.path.join(save_dir, "tracker.yml"), "w") as f:
        yaml.dump(tracker, f)
    
    avg_stats = {}
    for key in tracker[seeds[0]].keys():
        values = [tracker[seed][key] for seed in seeds]
        try:
            avg_stats[key] = {"mean": float(np.mean(values)),
                            "std": float(np.std(values))}
        except TypeError:
            continue
    for key in avg_stats.keys():
        print(f"{key}: {avg_stats[key]['mean']} +/- {avg_stats[key]['std']}")


### Plotting and printing functions

def extract_numeric(x):
        if isinstance(x, (float, int)):
            return x
        elif isinstance(x, list, tuple):
            if len(x) == 1:
                return float(x[0])
            else:
                raise ValueError(f"List found with more than one element: {x}")
        elif isinstance(x, str):
            try:
                return float(x.strip("%"))
            except ValueError:
                raise ValueError(f"String found that cannot be converted to float: {x}")
        elif isinstance(x, np.generic):
            return float(x)
        elif isinstance(x, dict):
            # Try common keys
            for k in ['mean', 'value']:
                if k in x:
                    return extract_numeric(x[k])
            raise ValueError(f"Dict found with no usable keys: {x}")
        else:
            raise TypeError(f"Unsupported type in tracker stats: {type(x)} — value: {x}")
        

def print_best_params(tracker, param_labels=None):
    aggregated = defaultdict(list)

    for seed_dict in tracker.values():
        for params, stats in seed_dict.items():
            aggregated[params].append(stats["last_val_ba_nospur"])

    averaged_ba = {params: np.mean(scores) for params, scores in aggregated.items()}
    best_params = max(averaged_ba, key=averaged_ba.get)
    best_score = averaged_ba[best_params]
    print(f"Best params: {best_params} with BA: {best_score}")


def collapse_tracker_over_seeds(tracker, param_index):
    """
    Returns:
        collapsed_dict: dict of fixed_param_value -> {
            other_param_tuple: list of all seed scores
        }
    """
    all_entries = []
    for seed, seed_data in tracker.items():
        for params, stats in seed_data.items():
            score = extract_numeric(stats["last_val_ba_nospur"])
            all_entries.append((params, score))

    collapsed_dict = defaultdict(lambda: defaultdict(list))
    for params, score in all_entries:
        fixed_val = params[param_index]
        other_params = tuple(params[j] for j in range(len(params)) if j != param_index)
        collapsed_dict[fixed_val][other_params].append(score)

    return collapsed_dict

def plot_param_effects(tracker, save_dir="plots", param_labels=None, also_plot_best=True):
    os.makedirs(save_dir, exist_ok=True)

    flat_entries = [
        (params, stats)
        for seed_data in tracker.values()
        for params, stats in seed_data.items()
    ]
    num_params = len(flat_entries[0][0])

    if param_labels is None:
        param_labels = [f"param_{i}" for i in range(num_params)]
    else:
        if not len(param_labels) == num_params:
            print(f"Warning: param_labels length {len(param_labels)} does not match number of parameters {num_params}. Using default labels.")
            raise ValueError("param_labels must match number of parameters")

    for i in range(num_params):
        # Collapse tracker over seeds for param i
        collapsed = collapse_tracker_over_seeds(tracker, i)

        # Prepare values for plotting
        x_vals = sorted(collapsed.keys())
        full_means, full_stds = [], []
        opt_means, opt_stds = [], []

        for val in x_vals:
            group = collapsed[val]

            # All scores for this param value (for normal curve)
            all_scores = [score for scores in group.values() for score in scores]
            full_means.append(np.mean(all_scores))
            full_stds.append(np.std(all_scores))

            # Find best-performing config (by mean over seeds)
            best_config, best_scores = max(group.items(), key=lambda item: np.mean(item[1]))
            
            if len(best_scores) < 2:
                print(f"Warning: best config for {param_labels[i]} = {val} has only {len(best_scores)} score(s): {best_scores}")
            
            opt_means.append(np.mean(best_scores))
            opt_stds.append(np.std(best_scores))

        x_vals = np.array(x_vals)
        has_inf = -1 in x_vals

        if has_inf:
            # Sort and move -1 to the end
            x_vals = np.array(x_vals)
            sort_idx = np.argsort(x_vals)  # pushes -1 to end
            sort_idx = list(sort_idx)
            sort_idx = sort_idx[1:] + [sort_idx[0]] 
        else:
            sort_idx = np.argsort(x_vals)
        x_vals = x_vals[sort_idx]
        full_means = np.array(full_means)[sort_idx]
        full_stds = np.array(full_stds)[sort_idx]
        opt_means = np.array(opt_means)[sort_idx]
        opt_stds = np.array(opt_stds)[sort_idx]

        if has_inf:
            # Replace -1 with dummy high value
            x_inf = max(x_vals[x_vals != -1]) + 2
            plot_x = np.where(x_vals == -1, x_inf, x_vals)
            xticks = list(plot_x)
            xticklabels = [r'$\infty$' if x == x_inf else str(x) for x in plot_x]
        else:
            plot_x = x_vals
            xticks = list(plot_x)
            xticklabels = [str(x) for x in xticks]

        plt.figure(figsize=(8, 6))

        # Plot full_means
        if has_inf:
            # Shift only x=0 → 0.1 for plotting, not for labels
            plot_x_safe = np.array([0.1 if x == 0 else x for x in plot_x])
            line_1 = plt.plot(plot_x_safe, full_means, 'o-', label="All configs")[0]

            plt.plot(plot_x[-2:], full_means[-2:], 'o--', color=line_1.get_color())
            plt.fill_between(plot_x_safe[:-1], full_means[:-1] - full_stds[:-1], full_means[:-1] + full_stds[:-1],
                            alpha=0.2, color=line_1.get_color())
            plt.fill_between(plot_x_safe[-2:], full_means[-2:] - full_stds[-2:], full_means[-2:] + full_stds[-2:], 
                            alpha=0.2, color=line_1.get_color(), hatch='///', edgecolor="black", linewidth=0.5)
        else:
            plot_x_safe = np.array([0.1 if x == 0 else x for x in plot_x])
            line_1 = plt.plot(plot_x_safe, full_means, 'o-', label="All configs")[0]
            plt.fill_between(plot_x_safe, full_means - full_stds, full_means + full_stds,
                            alpha=0.2, color=line_1.get_color())
        x_label_mapping = {"alpha": r"$\alpha$",
                           "cav_recomp": r"$I_{rec}$",
                           "cav_start": r"$\tilde t$"}
        # Optional second line
        if also_plot_best:
            if has_inf:
                line_2 = plt.plot(plot_x_safe[:-1], opt_means[:-1], 's--', label=f"Best {x_label_mapping[param_labels[i]]}")[0]
                plt.plot(plot_x_safe[-2:], opt_means[-2:], 's:', color=line_2.get_color())
                plt.fill_between(plot_x_safe[:-1], opt_means[:-1] - opt_stds[:-1], opt_means[:-1] + opt_stds[:-1],
                                alpha=0.2, color=line_2.get_color())
                plt.fill_between(plot_x_safe[-2:], opt_means[-2:] - opt_stds[-2:], opt_means[-2:] + opt_stds[-2:],
                                alpha=0.2, color=line_2.get_color(), hatch='///', edgecolor="black", linewidth=0.5)

            else:
                line_2 = plt.plot(plot_x_safe, opt_means, 's--', label=f"Best {x_label_mapping[param_labels[i]]}")[0]
                plt.fill_between(plot_x_safe, opt_means - opt_stds, opt_means + opt_stds,
                                alpha=0.2, color=line_2.get_color())

        # Final touches
        plt.xticks(xticks, xticklabels)
        
        plt.xlabel(x_label_mapping[param_labels[i]], fontsize=20)
        plt.ylabel("Validation Balanced Accuracy +/- std", fontsize=20)
        plt.tick_params(axis='both', which='major', labelsize=16)
        plt.tick_params(axis='both', which='minor', labelsize=12)
        # plt.title(f"Effect of {param_labels[i]} +/- STD")
        plt.grid(True)
        if also_plot_best:
            plt.legend(loc='upper right', fontsize=16)

        filename = f"val_acc_{param_labels[i]}.pdf"
        log_scale_params = {"alpha"}
        from matplotlib.ticker import FixedLocator, FuncFormatter

        if param_labels[i] in log_scale_params:
            plt.xscale("log")
            # Ticks: use original values for labels, but safe values for positions
            tick_vals = plot_x_safe
            tick_labels = ['0' if x == 0.1 else str(int(x)) if x == int(x) else str(x) for x in plot_x]

            plt.gca().xaxis.set_major_locator(FixedLocator(tick_vals))
            plt.gca().xaxis.set_major_formatter(FuncFormatter(lambda x, _: tick_labels[np.argmin(np.abs(tick_vals - x))]))
        plt.savefig(os.path.join(save_dir, filename), dpi=300)
        plt.close()
    print(f"Hypertune plots saved to {save_dir}")

def print_ETA(start_time, done_counter, seeds, N):
    elapsed = time() - start_time
    total = len(seeds) * N
    frac_done = done_counter / total
    remaining = (1 - frac_done) * elapsed/frac_done
    est_total = elapsed + remaining
    #printing time elapsed and eta in hh:mm:ss format
    def format_time(seconds):
        return f"{int(seconds // 3600):02}:{int((seconds % 3600) // 60):02}:{int(seconds % 60):02}"
    elapsed_str = format_time(elapsed)
    remaining_str = format_time(remaining)
    est_total_str = format_time(est_total)
    print(f"Time elapsed: {elapsed_str} | ETA: {remaining_str} | Est total: {est_total_str}")

def analyze_tracker_file(tracker_path, param_labels=None, title="", also_plot_best=True):
    """
    Load a tracker.pkl file (using pickle), fix formatting, and run summary + plots.
    """
    with open(tracker_path, 'rb') as f:
        tracker = pickle.load(f)

    # Infer save directory from tracker path
    save_dir = os.path.join(os.path.dirname(tracker_path), f"plots_{title}")

    print(f"Analyzing tracker at: {tracker_path}")
    print_best_params(tracker, param_labels=param_labels)
    plot_param_effects(tracker, save_dir=save_dir, param_labels=param_labels, also_plot_best=also_plot_best)



def optuna_objective(trial, args, seeds):
    args = copy.deepcopy(args)
    # Hyperparameter for all trials
    recompute_flag = trial.suggest_categorical("recompute_interval", [True, False])
    recompute_interval = trial.suggest_int("recompute_interval", 1, 10)
    args.recompute_interval = recompute_interval if recompute_flag else -1
    
    # Suggest hyperparameters based on tune_mode
    if args.tune_mode == "static":
        args.alpha = trial.suggest_float("alpha", 0.1, 1e4, log=True)
        args.lcr_loss_start = trial.suggest_int("lcr_loss_start", 0, 10)
    elif args.tune_mode == "dynamic":
        args.weight_scheduler = True
        args.alpha_start = trial.suggest_float("alpha_start", 0.1, 1e4, log=True)
        args.alpha_end = trial.suggest_float("alpha_end", 1, 1e4, log=True)
        args.beta_start = 1 #trial.suggest_float("beta_start", 1.0, 5.0)
        args.beta_end = trial.suggest_float("beta_end", 0.0, 1.0)
        args.scheduler_func = trial.suggest_categorical("scheduler_func", args.sched_funcs)
    elif args.tune_mode == "3stage":
        args.use_3stage = True
        args.stage2_epochs = trial.suggest_int("stage2_epochs", 1, 15)
        args.stage3_epochs = trial.suggest_int("stage3_epochs", 1, 5)
        args.lr_2 = trial.suggest_float("lr_2", 1e-6, 1e-2, log=True)
        args.lr_3 = trial.suggest_float("lr_3", 1e-6, 1e-4, log=True)
    else:
        raise ValueError(f"Unknown tune_mode: {args.tune_mode}")

    if args.losstype == 'distance' and args.concept_function == "filter_cav":
        args.lcr_margin = trial.suggest_float("lcr_margin", 0.01, 1.0)
    elif args.concept_function == "car":
        args.losstype = "distance"
        args.lcr_margin = 0
    elif args.losstype =="distance":
        raise ValueError("losstype 'distance' is only applicable for filter_cav or car concept functions")
    val_scores = []

    for seed in seeds:
        args.seed = seed

        # Get data
        train_loader, val_loader, test_loader = get_dataloaders(
            args.experiment_type, batch_size = args.batch_size, seed=seed
        )

        # Run training
        if args.tune_mode == "3stage":
            stats = train_model_in_stages(
                args, train_loader, val_loader, test_loader=test_loader,
                print_flag=False, return_only_metric=True
            )
            val_score = stats["last_val_ba_nospur"]
        else:
            stats = train_model(
                args, train_loader, val_loader,
                save_flag=False, return_stats=True, print_flag=False
            )
            val_score = stats["last_val_ba_nospur"]

        val_scores.append(val_score)
        gc.collect()
        torch.cuda.empty_cache()

    return float(np.mean(val_scores))  # Optuna maximizes this if direction="maximize"


def run_optuna(args, seeds, n_trials=300):
    import optuna
    from optuna.samplers import TPESampler
    import joblib
    import os

    study_name = f"optuna_{args.tune_mode}"
    storage_path = os.path.join(args.save_dir, f"{study_name}.pkl")
    i =1
    while os.path.exists(storage_path):
        storage_path = os.path.join(args.save_dir, f"{study_name}_{i}.pkl")
        i += 1

    sampler = TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    study.optimize(lambda trial: optuna_objective(trial, args, seeds), n_trials=n_trials)

    print(f"Best trial for {args.tune_mode}:")
    print(study.best_trial)

    joblib.dump(study, storage_path)
    print(f"Study saved to {storage_path}")
