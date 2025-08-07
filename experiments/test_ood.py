import os
import torch
import gc
from train_utils import test_model, train_model
from dataloaders import get_dataloaders
import argparse
from baselines.train_baselines import run_training
from utils.utils import load_args_from_yaml

def evaluate_model_on_dataset(args, dataset_name, model=None):
    print(f"\n🔍 Evaluating on {dataset_name}...")

    # Override args
    args.dataset_name = dataset_name
    args.data_dir = f"../datasets/OOD/{dataset_name}"
    args.label_file = f"../datasets/OOD/{dataset_name}/merged_data.csv"

    # Get dataloaders
    args.train_ratio = args.val_ratio = 0.0  # No training/validation split for OOD evaluation
    _, _, test_loader = get_dataloaders(args)

    if model is None:
        results = test_model(args, test_loader, save_path = args.starting_weights)
    else:
        results = test_model(args, test_loader, model=model, save_path = None)

    all_preds, all_labels, test_accuracy, balanced_accuracy, conf_matrix = results
    print(f"Results for {dataset_name}:")
    print(f"Test Accuracy: {test_accuracy:.4f}, Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix}")

    # Cleanup
    del test_loader
    torch.cuda.empty_cache()
    gc.collect()
    return balanced_accuracy



def seed_everything(seed=42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default = "base_config_ood.yml", help="Path to args.yml or saved config file")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the training dataset directory")
    parser.add_argument("--label_file", type=str, required=True, help="Path to the label file for the dataset")
    parser.add_argument("--path_concepts", type=str, default=None, help="Path to the concepts file for the dataset")
    parser.add_argument("--datasets", nargs="+", default = ["EYEPACS"], help="List of datasets to evaluate on, default is all except EYEPACS, which is 80K big")
    parser.add_argument("--use_lcrreg", action="store_true", help="Use LCR loss for evaluation")
    parser.add_argument("--model_tag", type=str, default="vanilla", help="Model tag for saving purposes, makes a subdir")
    parser.add_argument("--pcbmh", action="store_true", help="Use PCB-MH model for evaluation")
    parser.add_argument("--save_dir", type=str, default="results/ood_evaluation", help="Directory to save results")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of classes in the dataset")
    args_cli = parser.parse_args()
    base_args = load_args_from_yaml(args_cli.config)
    if args_cli.pcbmh:
        base_args.lr = 1e-6
        base_args.weight_decay = 1e-5
        base_args.epochs1 = 12
        base_args.epochs2 = 1
        base_args.epochs3 = 4
        base_args.lr2 = 0.00040754500991241403
        base_args.lr3 = 7.671581467030703e-05
        base_args.weight_decay2 = 1.67030091589769e-06
        base_args.weight_decay3 = 8.383474961481603e-05
        base_args.baseline_type = "pcbm" #Will turn into PCBM-h by the args.pcbmh flag

    for key, value in vars(args_cli).items():
        if value is not None:
            setattr(base_args, key, value)
    # base_args.starting_weights = args_cli.starting_weights
    base_args.test_only = True
    base_seed = 13
    results = {}
    train_loader, val_loader, test_loader = get_dataloaders(base_args)
    base_args.save_dir += f"/{base_args.model_tag}/"
    
    i = 0
    save_dir = base_args.save_dir
    while os.path.exists(save_dir):
        save_dir = f"{base_args.save_dir}_{i}"
        i += 1
    base_args.save_dir = save_dir
    os.makedirs(base_args.save_dir)
    print(f"Using save directory: {base_args.save_dir}")
    for key, value in vars(base_args).items():
        if value is not None:
            print(f"{key}: {value}")
    results ={dataset_name: [] for dataset_name in args_cli.datasets}
    for s in range(5):
            seed_everything(base_seed + s)
            base_args.seed = base_seed + s
            print(f"\n🔄 Running evaluation with seed {base_seed+5} ")
            base_args.starting_weights = None
            
            if base_args.pcbmh:
                model = run_training(base_args, loaders=(train_loader, val_loader, test_loader), print_flag = True, return_model = True, test=True)
                print(f"Model trained with seed {base_seed + s}, now evaluating on datasets...")
                # Evaluate on each dataset
                for dataset_name in args_cli.datasets:
                    print(f"\n🔍 Evaluating on {dataset_name}")
                    results[dataset_name].append(evaluate_model_on_dataset(base_args, dataset_name, model))
                    print(f"results[{dataset_name}][-1]: {results[dataset_name][-1]:.4f}")
            else:
                print(f"lr : {base_args.lr}{type(base_args.lr)}, weight_decay: {base_args.weight_decay}{type(base_args.weight_decay)}")
                base_args.return_best_model = True
                model_path = train_model(base_args, train_loader, val_loader, print_flag = True)
                print(f"Model trained with seed {base_seed + s}, now evaluating on datasets...")
                base_args.starting_weights = model_path
                # Evaluate on each dataset
                for dataset_name in args_cli.datasets:
                    print(f"\n🔍 Evaluating on {dataset_name}")
                    results[dataset_name].append(evaluate_model_on_dataset(base_args, dataset_name))
                    print(f"results[{dataset_name}][-1]: {results[dataset_name][-1]:.4f}")
    
    # Calculate average results
    for dataset_name, res_list in results.items():
        avg_result = sum(res_list) / len(res_list)
        results[dataset_name] = avg_result
        print(f"Average result for {dataset_name}: {avg_result:.4f}")
        print(f"std for {dataset_name}: {torch.std(torch.tensor(res_list)).item():.4f}")
            