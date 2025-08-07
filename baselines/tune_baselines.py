import os
import argparse
from baselines.train_baselines import run_training
from copy import deepcopy
import optuna

import ast
from types import SimpleNamespace
from dataloaders import get_dataloaders
from utils.utils import load_args_from_yaml


def parse_params(file_path):
    """
    Parses a text file to extract hyperparameters as a Namespace.

    Args:
        file_path (str): Path to the file.

    Returns:
        SimpleNamespace: Hyperparameters as attributes.
    """
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith("Best hyperparameters:"):
                try:
                    dict_str = line.split(":", 1)[1].strip()
                    hyperparams = ast.literal_eval(dict_str)
                    return SimpleNamespace(**hyperparams)
                except Exception as e:
                    raise ValueError(f"Failed to parse hyperparameters: {e}")

    raise ValueError("No 'Best hyperparameters:' line found in the file.")

def objective(trial, args, loaders=None):
    args = deepcopy(args)
    args.lr = trial.suggest_float("lr", 1e-6, 1e-3, log=True)
    args.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    if args.baseline_type == "pcbm":
        args.epochs1 = trial.suggest_int("epochs1", 5, 20)
        args.epochs2 = trial.suggest_int("epochs2", 1, 5)
        if args.pcbmh:
            args.epochs3 = trial.suggest_int("epochs3", 1, 5)
        else:
            args.epochs3 = 0
        args.lr2 = trial.suggest_float("lr2", 1e-6, 1e-3, log=True)
        args.lr3 = trial.suggest_float("lr3", 1e-6, 1e-3, log=True)
        args.weight_decay2 = trial.suggest_float("weight_decay2", 1e-6, 1e-3, log=True)
        args.weight_decay3 = trial.suggest_float("weight_decay3", 1e-6, 1e-3, log=True)
    elif args.baseline_type == "linear_probe" or args.baseline_type == "aux_head":
        args.epochs = trial.suggest_int("epochs", 5, 25)
        args.lr_aux = trial.suggest_float("lr_aux", 1e-6, 1e-3, log=True)
        args.weight_decay_aux = trial.suggest_float("weight_decay_aux", 1e-6, 1e-2, log=True)
        args.aux_lambda = trial.suggest_float("aux_lambda", 0.01, 10.0, log=True)
    else:
        raise ValueError(f"Unknown baseline type: {args.baseline_type}")
    args.model_tag = f"{args.model_name}_{args.baseline_type}_trial_{trial.number}"
    args.save_dir = f"{args.save_dir}/{args.model_tag}"
    return run_training(args, validate=True, loaders=loaders)


def get_results(args, use_optuna = True):
    if use_optuna:
        loaders = get_dataloaders(args)
        study = optuna.create_study(direction="maximize")
        study.optimize(lambda trial: objective(trial, args, loaders=loaders), n_trials=args.n_trials)
        print("Best hyperparameters:", study.best_params)
        print("Best validation accuracy:", study.best_value)
        #save the parameters to a file
        with open(os.path.join(args.save_dir, "best_params.txt"), "w") as f:
            f.write(f"Best hyperparameters: {study.best_params}\n")
            f.write(f"Best validation accuracy: {study.best_value}\n")
        print(f"Study saved to {args.save_dir}/best_params.txt")
        #set the best parameters, and run run_training with test=True
        args.save_dir = f"{args.save_dir}/best_model"
        for key, value in study.best_params.items():
            setattr(args, key, value)
    else:
        print(f"Using best hyperparameters ")
        path = f"{args.best_params_path}/frac_{str(int(args.spurious_fraction))}.0/best_params.txt"
        best_params = parse_params(path)
        print("Best hyperparameters from file: " + path)
        print(best_params)
        for key, value in best_params.__dict__.items():
            setattr(args, key, value)
    print(f"Running final training with best parameters in {args.save_dir}")
    results = {"spur_ba": [], "revspur_ba": [], "nospur_ba": []}
    for i in range(5):
        loaders = get_dataloaders(args)
        spur_ba, revspur_ba, nospur_ba = run_training(args, loaders=loaders, test=True, print_flag=True)
        print(f"Trial {i+1} results:")
        print(f"spur test BA for spur = {args.spurious_fraction}: {spur_ba}")
        print(f"revspur test BA for spur = {args.spurious_fraction}: {revspur_ba}")
        print(f"nospur test BA for spur = {args.spurious_fraction}: {nospur_ba}")
        args.seed += 1
        results['spur_ba'].append(spur_ba)
        results['revspur_ba'].append(revspur_ba)
        results['nospur_ba'].append(nospur_ba)
    spur_ba = sum(results['spur_ba']) / len(results['spur_ba'])
    revspur_ba = sum(results['revspur_ba']) / len(results['revspur_ba'])
    nospur_ba = sum(results['nospur_ba']) / len(results['nospur_ba'])
    print(f"Average spur test BA for spur = {args.spurious_fraction}: {spur_ba}")
    print(f"Average revspur test BA for spur = {args.spurious_fraction}: {revspur_ba}")
    print(f"Average nospur test BA for spur = {args.spurious_fraction}: {nospur_ba}")
    std_spur_ba = (sum([(x - spur_ba) ** 2 for x in results['spur_ba']]) / len(results['spur_ba'])) ** 0.5
    std_revspur_ba = (sum([(x - revspur_ba) ** 2 for x in results['revspur_ba']]) / len(results['revspur_ba'])) ** 0.5
    std_nospur_ba = (sum([(x - nospur_ba) ** 2 for x in results['nospur_ba']]) / len(results['nospur_ba'])) ** 0.5
    print(f"Standard deviation spur test BA for spur = {args.spurious_fraction}: {std_spur_ba}")
    print(f"Standard deviation revspur test BA for spur = {args.spurious_fraction}: {std_revspur_ba}")
    print(f"Standard deviation nospur test BA for spur = {args.spurious_fraction}: {std_nospur_ba}")
    # return spur_ba, revspur_ba, nospur_ba
    return (spur_ba, std_spur_ba), (revspur_ba, std_revspur_ba), (nospur_ba, std_nospur_ba)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="resnet50")
    parser.add_argument('--best_params_path', type = str, default = "baselines/best_params", help="Path to the best parameters file")
    parser.add_argument("--baseline_type", type=str, choices=["pcbm", "linear_probe", "aux_head"], required=True)
    parser.add_argument("--pcbmh", action="store_true", help="Whether to use PCBM-h model. Only relevant for PCBM baseline.")
    parser.add_argument("--starting_weights", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    # parser.add_argument("--lr", type=float, default=1e-5)
    # parser.add_argument("--weight_decay", type=float, default=1e-4)
    # parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--label_file", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--model_tag", type=str, default=None)
    parser.add_argument("--aux_data_dir", type=str, default=None)
    parser.add_argument("--aux_label_file", type=str, default=None)
    parser.add_argument("--aux_lambda", type=float, default=1.0)
    parser.add_argument("--cav_layer", type=str, default="layer4.0.downsample.0")
    parser.add_argument("--use_lcrreg", action="store_true", help="Whether to use LCR loss")    
    parser.add_argument("--alpha", type=float, default=0, help="Weight for the LCR loss")
    # Only for pcbm
    # parser.add_argument("--epochs1", type=int, default=15, help="Number of epochs for the first stage of training")
    # parser.add_argument("--epochs2", type=int, default=10, help="Number of epochs for the second stage of training")
    # parser.add_argument("--epochs3", type=int, default=5, help="Number of epochs for the third stage of training")
    # For dataloaders
    parser.add_argument("--path_sample_weights", type=str, default="class_weights_training.csv", help="Path to save class weights")
    parser.add_argument("--use_dataset_stats", type=bool, default=True, help="Whether to use dataset mean and std")
    parser.add_argument("--fair_sampling", action="store_true", default = True, help="Whether to use fair sampling")
    parser.add_argument("--spurious_stochastic", action="store_true")
    parser.add_argument("--train_ratio", type=float, default=0.75)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    #test_ratio is implicitly defined as: 1 - train_ratio - val_ratio
    parser.add_argument("--path_concepts", type=str, default=None, help="Path to concepts")
    parser.add_argument("--spurious_fraction", type=float, default=0.0, help="Fraction of spurious feature")
    parser.add_argument("--experiment_type", type=str, default="binary", choices=["binary", "multiclass"], help="Type of experiment: binary or multiclass")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--dataset_name", type=str, default="APTOS", help="Name of the dataset")
    # Needed for compatibility
    parser.add_argument("--elements", type= bool, default=False, help="Whether to use elements in the dataset")
    parser.add_argument("--concept_function", type=str, default='filter_cav', help= 'used for compatibility for CAVmanager, dont need to change this')
    parser.add_argument("--recompute_interval", type=int, default=-1, help="only used for compatibility, not used in this script")
    # for this
    parser.add_argument("--spurious_fractions",nargs="+", type=float, default=[0,25,50,75,100], help="Fraction of spurious feature")
    parser.add_argument("--n_trials", type=int, default=100, help="Number of trials for hyperparameter tuning")
    parser.add_argument("--config", type=str, default = "base_config.yml", help="Path to args.yml or saved config file")
    args = parser.parse_args()
    print("Running Optuna for hyperparameter tuning...")
    args.save_dir = f"{args.save_dir}/{args.model_name}_{args.baseline_type}"
    args.save_dir = args.save_dir if args.model_tag is None else f"{args.save_dir}/{args.model_tag}"
    base_args = load_args_from_yaml(args.config)
    for key, value in vars(args).items():
        if value is not None:
            setattr(base_args, key, value)
    args = base_args
    for key, value in vars(args).items():
        print(f"{key}: {value}")

    i =0
    if os.path.exists(args.save_dir):
        while os.path.exists(f"{args.save_dir}_trial_{i}"):
            i += 1
        args.save_dir = f"{args.save_dir}_trial_{i}"
        
    print(f"Save directory root: {args.save_dir}")
    save_dir_root = args.save_dir
    results = {}
    if args.spurious_fractions:
        for spurious_fraction in args.spurious_fractions:
            args.spurious_fraction = spurious_fraction
            args.save_dir = f"{save_dir_root}/spurious_fraction_{spurious_fraction}"
            if not os.path.exists(args.save_dir):
                os.makedirs(args.save_dir)
            print(f"Creating save directory: {args.save_dir}")
            print(f"Using spurious fraction: {args.spurious_fraction}")
            results[spurious_fraction] = get_results(args, use_optuna=False)
    
        print("Final results:")
        for spurious_fraction, test_ba in results.items():
            print(f"Spur test BA for spurious fraction {spurious_fraction}: {test_ba[0]}")
            print(f"RevSpur test BA for spurious fraction {spurious_fraction}: {test_ba[1]}")
            print(f"NoSpur test BA for spurious fraction {spurious_fraction}: {test_ba[2]}")
        #save to df file
        import pandas as pd
        results_df = pd.DataFrame.from_dict(results, orient='index', columns=['spur_ba', 'revspur_ba', 'nospur_ba'])
        results_df.index.name = 'spurious_fraction'
        results_df.to_csv(os.path.join(args.save_dir, "results.csv"))
        print(f"Results saved to {args.save_dir}/results.csv")

    else:
        args.spurious_fraction = 0.0
        results[args.spurious_fraction] = get_results(args)
        print(f"Test BA for spurious fraction {args.spurious_fraction}: {results[args.spurious_fraction]}")
    
    