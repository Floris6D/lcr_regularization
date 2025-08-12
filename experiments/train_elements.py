import argparse
import yaml
from train_elements_utils import train_elements, hypertune_standard, run_comparison, run_optuna
from multi_model_comparison import compare_models
from utils.utils import load_args_from_yaml

if __name__ == "__main__": 
    print("Starting main")	
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base_config.yml", help="Path to args.yml or saved config file, all args in this file will be overwritten by command line args")
    parser.add_argument("--model_name", type=str,  help="Model to train (resnet50, resnet121, densenet, inceptionv3)")
    parser.add_argument("--starting_weights", type=str,  help="Path to starting weights, if not training from pretrained")
    parser.add_argument("--batch_size", type=int, help="Batch size") 
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--lr_patience", type=int, help="Number of epochs to wait before reducing learning rate")
    parser.add_argument("--weight_decay", type=float, help="Weight decay")
    parser.add_argument("--patience", type=int, help="Early stopping patience")
    parser.add_argument("--min_epochs", type=int, help="Minimum number of epochs to train")
    parser.add_argument("--save_dir", type=str, help="Directory to save models")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--data_portion", type=float, help="Fraction of data to use")
    parser.add_argument("--fair_sampling", action="store_true", help="Whether to use fair sampling")
    parser.add_argument("--use_lcrreg", action="store_true", help="Whether to use LCR loss")
    parser.add_argument("--lcr_loss_start", type=int, help="Epoch to start using LCR loss")
    parser.add_argument("--alpha", type=float, help="Hyperparameter for scaling LCR loss")
    parser.add_argument("--recompute_interval", type=int, help="Recompute cavs after every n epochs (-1) for never")
    parser.add_argument("--model_tag", type=str, help="Tag for model name")
    parser.add_argument("--return_best_model", action="store_true", help="Whether to return the best model based on validation BA (otherwise returns last)")
    parser.add_argument("--test_only", action="store_true", help="Whether to only test the model")
    parser.add_argument("--dataset_name", type=str, help="Name of the dataset")
    parser.add_argument("--lcr_margin", type=float, help="LCR margin")
    parser.add_argument("--beta", type=float, help="Optional, shrink CE loss by this factor, when introducing LCR Loss")
    parser.add_argument("--losstype", type=str, help="Type of loss function for ci")
    parser.add_argument("--also_val_nospur", action="store_true", help="Whether to also validate on non spurious data")
    parser.add_argument("--eureka", action="store_true", help="Whether to use eureka")
    parser.add_argument("--concept_function", type=str, help="Which function to use for LCR, options filter_cav, pattern_cav, rcv, car")
    parser.add_argument("--pretrained", action='store_true', help='Whether to use pretrained model')
    ##Only for three stage training
    parser.add_argument("--use_3stage", action="store_true", help="Whether to use three stage training")
    parser.add_argument("--stage1_epochs", type=int, help="Number of epochs for stage 1")
    parser.add_argument("--stage2_epochs", type=int, help="Number of epochs for stage 2")
    parser.add_argument("--stage3_epochs", type=int, help="Number of epochs for stage 3")
    parser.add_argument("--cav_layer", type=str, help="Layer to use for CAVs")
    parser.add_argument("--intermediate_test", action="store_true", help="Whether to test the model before post-training")
    parser.add_argument("--lr_2", type=float, help="Multiplier for stage 2 learning rate") 
    parser.add_argument("--lr_3", type=float, help="Multiplier for stage 3 learning rate")
    ##LCR scheduler, currently not compatible with 3 stage training
    parser.add_argument("--weight_scheduler", action="store_true", help="Whether to use LCR scheduler")
    parser.add_argument("--scheduler_func", type=str, help="Function to use for LCR scheduler")
    parser.add_argument("--alpha_start", type=float, help="Start value for LCR scheduler")
    parser.add_argument("--alpha_end", type=float, help="End value for LCR scheduler")
    parser.add_argument("--beta_start", type=float, help="Start value for LCR scheduler")
    parser.add_argument("--beta_end", type=float, help="End value for LCR scheduler")
    
    #For training on elements
    parser.add_argument("--elements", action="store_true", help="Whether to train on elements")
    parser.add_argument("--experiment_type", type=str, help="Type of experiment to run")
    parser.add_argument("--val_every_epoch", action="store_true", help="Whether to validate every epoch")
    # For hypertuning standard regularization
    parser.add_argument("--hypertune_standard", action="store_true", help="Whether to hypertune standard")
    parser.add_argument("--alphas", type=float, nargs='+', help="List of alphas to hypertune")
    parser.add_argument("--cav_recomps", type=int, nargs='+', help="List of cav recomps to hypertune")
    parser.add_argument("--cav_starts", type=int, nargs='+', help="List of cav starts to hypertune")
    ## Comparison
    parser.add_argument("--test_significance", action="store_true", help="Whether compare to vanilla")
    parser.add_argument("--challenger_args", type=str, nargs ="+", help="Arguments for the challenger model, enter by name=value")
    parser.add_argument("--challenger_names", type=str, nargs ="+", help="Names of the challenger models")
    parser.add_argument("--seeds_file", type=str,  help="File with seeds for training")
    # Multi model comparison
    parser.add_argument("--hypertune_staged", action="store_true", help="Hypertune staged training (3-phase)")
    parser.add_argument("--stage2_epochs_list", type=int, nargs='+', help="Epoch counts to hypertune for stage 2")
    parser.add_argument("--stage3_epochs_list", type=int, nargs='+', help="Epoch counts to hypertune for stage 3")
    parser.add_argument("--lrs_2", type=float, nargs='+', help="Stage 2 LRs to hypertune")
    parser.add_argument("--lrs_3", type=float, nargs='+', help="Stage 3 LRs to hypertune")
    # tuning with optuna
    parser.add_argument("--optuna", action="store_true", help="Whether to use optuna for hyperparameter tuning")
    parser.add_argument("--tune_mode", type=str, choices=["static", "dynamic", "3stage"],
                        help="Mode for hyperparameter tuning: static, dynamic, or 3-stage")
    parser.add_argument("--optuna_n_trials", type=int, help="Number of trials for optuna")
    # multi-model multi-experiment comparison
    parser.add_argument("--compare_models", action="store_true",
                        help="Run five-model (no-LCR + 4 LCR funcs) benchmark")
    parser.add_argument("--experiment_types", type=str, nargs="+",
                        help="Which Elements experiments to sweep over")
    parser.add_argument("--concept_functions", type=str, nargs="+",
                        help="LCR variants (will be compared + the implicit no-LCR)")
    parser.add_argument("--save_results_dir", type=str, default="comparison_results",
                        help="Folder for tables / raw results / p-values")
    parser.add_argument("--optimal_params_file", type=str, default="optimal_params.yml",
                        help="Optional YAML mapping each concept_function → "
                            "its tuned hyper-parameters")
    #only for compatibility
    parser.add_argument("--spurious_fraction", type=float, help="only for compatibility, not used in Elements")

    args = parser.parse_args()
    base_args = load_args_from_yaml(args.config)
    for key, value in vars(args).items():
        if value is not None:
            setattr(base_args, key, value)
    args = base_args 


    args.elements = True
    if args.model_tag not in args.save_dir:
        args.save_dir = f"{args.save_dir}/{args.model_tag}"
    print(f"Save_dir: {args.save_dir}")
    normal_training = not (args.hypertune_standard or args.hypertune_smooth or args.hypertune_car or args.hypertune_staged or args.run_multiple_seeds or args.test_significance or args.optuna)

    
    if args.hypertune_smooth:
        args.weight_scheduler = True
        # args.cavs_recompute = 1
    
    if args.hypertune_standard or args.hypertune_smooth or args.hypertune_car  or args.hypertune_staged or args.optuna:
        args.use_lcrreg = True
    
    if not normal_training: args.also_val_nospur = True
    
    if not (normal_training or args.test_significance):
        print("loadings seeds")
        with open(args.seeds_file, "r") as f:
            seeds = yaml.safe_load(f)["seeds"]

    elif args.test_significance:
        print(f"loading seeds for TEST")
        with open("seeds_test.yml", "r") as f:
            seeds = yaml.safe_load(f)["seeds"]

    
    print("Arguments:")
    for arg in vars(args):
        print(f"{arg}: {getattr(args, arg)}")
    if args.optuna:
        print("Running optuna hyperparameter tuning")
        run_optuna(args, seeds, n_trials=args.optuna_n_trials)
    elif args.hypertune_standard:
        print("Hypertuning standard regularization")
        hypertune_standard(args, seeds)
    elif args.test_significance:
        print("Running significance test")
        run_comparison(args, seeds)
    elif args.compare_models:
        print("Running multi-model comparison")
        with open(args.seeds_file) as f:
            seeds = yaml.safe_load(f)["seeds"]
        compare_models(args, seeds)
    else:
        print("Normal training")
        train_elements(args, print_flag = True)