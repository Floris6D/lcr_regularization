from train_utils import train_model,  test_model, train_model_in_stages, run_optuna
from dataloaders import get_dataloaders

import argparse
import os
import yaml
import gc
import torch
import numpy as np
import pandas as pd

def main_single(args, test=True, loaders = None, print_flag  =False):
    if loaders is None:
        train_loader, val_loader, test_loader = get_dataloaders(args)
    else:
        train_loader, val_loader, test_loader = loaders
    if not args.test_only:
        best_params_path1 = os.path.join(args.save_dir, f"best_params_{args.model_name}.yml")
        best_params_path2 = os.path.join(os.path.dirname(args.save_dir), f"best_params_{args.model_name}.yml")
        best_params_path = best_params_path1 if os.path.exists(best_params_path1) else best_params_path2
        if os.path.exists(best_params_path):
            print(f"Loading best hyperparameters for {args.model_name}...")
            with open(best_params_path, "r") as f:
                best_params = yaml.safe_load(f)
                args.lr = best_params["lr"]
                args.weight_decay = best_params["weight_decay"]
        else:
            print(f"No hyperparameters found for {args.model_name}. Training with default hyperparameters.")
            print(f"Default hyperparameters: lr={args.lr}, weight_decay={args.weight_decay}")

        if not args.use_3stage:
            print(f"Training...")
            best_model_path = train_model(args, train_loader, val_loader, print_flag=print_flag)
            if not test:
                return best_model_path, test_loader

        else:
            print(f"Training in 3 stages...")
            best_model_path = train_model_in_stages(args, train_loader, val_loader, 
                                                    test_loader=test_loader if args.intermediate_test else None)
        print(f"Best model saved to {best_model_path}")

        print("Releasing memory...")
        torch.cuda.empty_cache()
        gc.collect()
    else:
        print("Skipping training")
        best_model_path  = args.starting_weights
    if test or args.test_only:
        print("Testing the model...")
        test_model(args, test_loader, best_model_path)

    del train_loader, val_loader, test_loader
    torch.cuda.empty_cache()
    gc.collect()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="resnet50", help="Model to train (resnet50, resnet121, densenet, inceptionv3)")
    parser.add_argument("--starting_weights", type=str, default=None, help="Path to starting weights, if not training from pretrained")
    parser.add_argument("--pretrained", action="store_true", help="Whether to use pretrained weights")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size") 
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate")
    parser.add_argument("--lr_patience", type=int, default=0, help="Number of epochs to wait before reducing learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--min_epochs", type=int, default=40, help="Minimum number of epochs to train")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset")
    parser.add_argument("--label_file", type=str, required=True, help="Path to label file")
    parser.add_argument("--save_dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use_dataset_stats", type=bool, default=True, help="Whether to use dataset mean and std")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--data_portion", type=float, default=1.0, help="Fraction of data to use")
    parser.add_argument("--fair_sampling", action="store_true", help="Whether to use fair sampling")
    parser.add_argument("--path_sample_weights", type=str, default="class_weights_training.csv", help="Path to save class weights")
    parser.add_argument("--use_lcrreg", action="store_true", help="Whether to use LCR loss")
    parser.add_argument("--path_concepts", type=str, default=None, help="Path to concepts")
    parser.add_argument("--lcr_loss_start", type=int, default=10, help="Epoch to start using LCR loss")
    parser.add_argument("--alpha", type=float, default=0.05, help="Hyperparameter for  scaling LCR loss")
    parser.add_argument("--recompute_interval", type=int, default=-1, help="Recompute cavs after every n epochs (-1) for never")
    parser.add_argument("--model_tag", type=str, default=None, help="Tag for model name")
    parser.add_argument("--spurious_fraction", type=float, default=0.0, help="Fraction of spurious feature")
    parser.add_argument("--train_ratio", type=float, default=0.60, help="Ratio of training data")
    parser.add_argument("--val_ratio", type=float, default=0.20, help="Ratio of validation data")
    parser.add_argument("--spurious_stochastic", action="store_true", help="Whether to use stochastic spurious feature")
    parser.add_argument("--return_best_model", action="store_true", help="Whether to return the best model based on validation BA (otherwise returns last)")
    parser.add_argument("--test_only", action="store_true", help="Whether to only test the model")
    parser.add_argument("--dataset_name", type=str, default="APTOS", help="Name of the dataset")
    parser.add_argument("--lcr_margin", type=float, default=0.3, help="LCR margin")
    parser.add_argument("--beta", type=float, default=1, help="Optional, shrink CE loss by this factor, when introducing LCR Loss")
    parser.add_argument("--losstype", type=str, default="cosine", help="Type of loss function for ci")
    parser.add_argument("--also_val_nospur", action="store_true", help="Whether to also validate on non spurious data")
    parser.add_argument("--eureka", action="store_true", help="Whether to use random correlations in second val loop")
    parser.add_argument("--concept_function", type=str, default="filter_cav", help="Which function to use for LCR, options filter_cav, pattern_cav, rcv, car")
    parser.add_argument("--val_every_epoch", action="store_true", help="Whether to validate every epoch")
    parser.add_argument("--experiment_type", type=str, default="binary", help="Type of experiment (binary, multiclass)")
    ##Only for three stage training
    parser.add_argument("--use_3stage", action="store_true", help="Whether to use three stage training")
    parser.add_argument("--stage1_epochs", type=int, default=0, help="Number of epochs for stage 1")
    parser.add_argument("--stage2_epochs", type=int, default=4, help="Number of epochs for stage 2")
    parser.add_argument("--stage3_epochs", type=int, default=3, help="Number of epochs for stage 3")
    parser.add_argument("--cav_layer", type=str, default=None, help="Layer to use for CAVs - none defaults to preset layer in model_wrappers.py")
    parser.add_argument("--intermediate_test", action="store_true", help="Whether to test the model before post-trainign")
    parser.add_argument("--stage2_mult", type=float, default=10, help="Multiplier for stage 2 learning rate") 
    ##LCR scheduler, currently not compatible with 3 stage training
    parser.add_argument("--weight_scheduler", action="store_true", help="Whether to use LCR scheduler")
    parser.add_argument("--scheduler_func", type=str, default="linear", help="Function to use for LCR scheduler")
    parser.add_argument("--alpha_start", type=float, default=0.00, help="Start value for LCR scheduler")
    parser.add_argument("--alpha_end", type=float, default=1, help="End value for LCR scheduler")
    parser.add_argument("--beta_start", type=float, default=1, help="Start value for LCR scheduler")
    parser.add_argument("--beta_end", type=float, default=0.3, help="End value for LCR scheduler")
    parser.add_argument("--elements", action="store_true", help="Whether to use elements dataset")
    # Optuna args
    parser.add_argument("--optuna", action="store_true", help="Whether to use Optuna for hyperparameter tuning")
    parser.add_argument("--n_trials", type=int, default=100, help="Number of trials for Optuna")
    parser.add_argument("--spurious_fractions", nargs="+", type=float, default=[0,25,50,75,100], help="List of spurious fractions to use for Optuna trials")
    parser.add_argument("--tune_mode", type = str, default = "static", help = "static dynamic or 3stage")
    parser.add_argument("--sched_funcs", type=str, nargs='+', default=["sin", "linear"], help="List of scheduler functions to hypertune")
    #saliency maps
    parser.add_argument("--saliency_maps", action="store_true", help="Whether to generate saliency maps")
    args = parser.parse_args()
    args.eureka = True
    args.also_val_nospur = True
    print(f"hardcoded eureka and also_val_nospur to True")
    args.val_every_epoch = True
    print(f"hardcoded val_every_epoch to True")
    args.fair_sampling = True
    print(f"hardcoded fair_sampling to True")
    args.pretrained = True
    print(f"hardcoded pretrained to True")
    if args.eureka and not args.spurious_fraction==0: args.also_val_nospur = True
    if args.model_name not in args.save_dir:
        args.save_dir = os.path.join(args.save_dir, args.model_name)
    if args.model_tag is not None:
        args.save_dir = os.path.join(args.save_dir, args.model_tag)
    if args.experiment_type == "multiclass":
        args.num_classes = 5
    elif args.experiment_type == "binary":
        args.num_classes = 2
    
    _save_dir = args.save_dir
    i=1	
    while os.path.exists(_save_dir):
        _save_dir = os.path.join(args.save_dir, f"{i}")
        i+=1
    args.save_dir = _save_dir
    print(f"Saving to {args.save_dir}")
    os.makedirs(args.save_dir, exist_ok=True)
        
    print("Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    #Save arguments as yml file to save dir
    with open(os.path.join(args.save_dir, "args.yml"), "w") as f:
        yaml.dump(vars(args), f)
    if args.optuna:
        print("Running Optuna for hyperparameter tuning...")
        results = {}
        for spurious_fraction in args.spurious_fractions:
            args.spurious_fraction = spurious_fraction
            print(f"Running Optuna for spurious fraction {spurious_fraction}...")
            args.save_dir = f"{_save_dir}/spurious_{spurious_fraction}"
            os.makedirs(args.save_dir, exist_ok=True)
            with open(os.path.join(args.save_dir, "args.yml"), "w") as f:
                yaml.dump(vars(args), f)
            ba_spur, ba_revspur, ba_nospur = run_optuna(args, seeds=[args.seed], n_trials=args.n_trials) 
            results[spurious_fraction] = ba_spur, ba_revspur, ba_nospur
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
        all_results = {}
        for spurious_fraction in args.spurious_fractions:
            
            seed_results = []
            og_seed = args.seed
            og_save_dir = args.save_dir
            for i in range(5):  # 5 seeds for each spurious fraction, or 1 for saliency maps
                if args.saliency_maps: break
                args.seed += 1  # increment seed

                print(f"Training model with spurious fraction {spurious_fraction} and seed {og_seed}...")

                args.spurious_fraction = spurious_fraction
                tag = "lcr" if args.use_lcrreg else "van"
                args.save_dir = f"{og_save_dir}/{tag}/spurious_{spurious_fraction}/seed_{args.seed}"
                os.makedirs(args.save_dir, exist_ok=True)

                with open(os.path.join(args.save_dir, "args.yml"), "w") as f:
                    yaml.dump(vars(args), f)

                best_model_path, test_loader = main_single(args, test=False, print_flag=True)

                # Test on spurious
                args.eureka = False
                _, _, _, test_ba_spur, _ = test_model(args, test_loader, save_path=best_model_path, model=None, print_flag=True)

                # Test on reversed spurious
                args.eureka = True
                _, _, _, test_ba_revspur, _ = test_model(args, test_loader, save_path=best_model_path, model=None, print_flag=True)

                # Test on no spurious
                args.spurious_fraction = 0
                _, _, test_ba_nospur, _, _ = test_model(args, test_loader, save_path=best_model_path, model=None, print_flag=True)

                print(f"Spur test BA: {test_ba_spur}")
                print(f"RevSpur test BA: {test_ba_revspur}")
                print(f"NoSpur test BA: {test_ba_nospur}")

                seed_results.append((test_ba_spur, test_ba_revspur, test_ba_nospur))
            #Generate saliency maps if requested
            if args.saliency_maps:
                assert args.starting_weights is not None, "Starting weights must be provided for saliency maps"
                from saliency_maps import generate_saliency_grad
                print("Generating saliency maps...")
                args.batch_size = 1  # Set batch size to 1 for saliency maps
                args.spurious_fraction = 100.0  # Set to 100% for saliency maps
                _,_, test_loader = get_dataloaders(args)
                test_loader.dataset.turn_spurious_on()
                # test_loader.dataset.reverse_collerations()
                args.save_dir = f"{og_save_dir}/saliency_maps/"

                generate_saliency_grad(args.starting_weights, test_loader, args, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                import sys
                sys.exit(1)
            args.seed = og_seed # reset seed for next spurious fraction
            # Compute mean and std across seeds
            seed_results = np.array(seed_results)  # shape (5, 3)
            means = seed_results.mean(axis=0)
            stds = seed_results.std(axis=0)

            all_results[spurious_fraction] = {
                "spur_mean": means[0], "spur_std": stds[0],
                "revspur_mean": means[1], "revspur_std": stds[1],
                "nospur_mean": means[2], "nospur_std": stds[2]
            }

        # Display results
        print("Final aggregated results:")
        for sp_frac, vals in all_results.items():
            print(f"Spurious fraction {sp_frac}:")
            print(f"  Spur     BA: {vals['spur_mean']:.4f} ± {vals['spur_std']:.4f}")
            print(f"  RevSpur  BA: {vals['revspur_mean']:.4f} ± {vals['revspur_std']:.4f}")
            print(f"  NoSpur   BA: {vals['nospur_mean']:.4f} ± {vals['nospur_std']:.4f}")

        # Save to CSV
        results_df = pd.DataFrame.from_dict(all_results, orient='index')
        results_df.index.name = 'spurious_fraction'
        results_df.to_csv(os.path.join(_save_dir, "aggregated_results.csv"))
        print(f"Results saved to {_save_dir}/aggregated_results.csv")
        

