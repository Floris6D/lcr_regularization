import argparse
import yaml
from train_elements_utils import train_elements, get_vanilla_scores, hypertune_standard, hypertune_smooth, hypertune_standard_car, run_multiple_seeds, run_comparison, hypertune_staged_training, run_optuna
from multi_model_comparison import compare_models

if __name__ == "__main__": 
    print("Starting main")	
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="resnet18", help="Model to train (resnet50, resnet121, densenet, inceptionv3)")
    parser.add_argument("--starting_weights", type=str, default=None, help="Path to starting weights, if not training from pretrained")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size") 
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--lr_patience", type=int, default=0, help="Number of epochs to wait before reducing learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--min_epochs", type=int, default=40, help="Minimum number of epochs to train")
    parser.add_argument("--save_dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--data_portion", type=float, default=1.0, help="Fraction of data to use")
    parser.add_argument("--fair_sampling", action="store_true", help="Whether to use fair sampling")
    parser.add_argument("--use_lcrreg", action="store_true", help="Whether to use LCR loss")
    parser.add_argument("--lcr_loss_start", type=int, default=0, help="Epoch to start using LCR loss")
    parser.add_argument("--alpha", type=float, default=1, help="Hyperparameter for  scaling LCR loss")
    parser.add_argument("--recompute_interval", type=int, default=5, help="Recompute cavs after every n epochs (-1) for never")
    parser.add_argument("--model_tag", type=str, default='tag_placeholder', help="Tag for model name")
    parser.add_argument("--return_best_model", action="store_true", help="Whether to return the best model based on validation BA (otherwise returns last)")
    parser.add_argument("--test_only", action="store_true", help="Whether to only test the model")
    parser.add_argument("--dataset_name", type=str, default="elements", help="Name of the dataset")
    parser.add_argument("--lcr_margin", type=float, default=0.3, help="LCR margin")
    parser.add_argument("--beta", type=float, default=1, help="Optional, shrink CE loss by this factor, when introducing LCR Loss")
    parser.add_argument("--losstype", type=str, default="cosine", help="Type of loss function for ci")
    parser.add_argument("--also_val_nospur", action="store_true", help="Whether to also validate on non spurious data")
    parser.add_argument("--eureka", action="store_true", help="Whether to use eureka")
    parser.add_argument("--concept_function", type=str, default="filter_cav", help="Which function to use for LCR, options filter_cav, pattern_cav, rcv, car")
    parser.add_argument('--pretrained', action='store_true', help='Whether to use pretrained model')
    ##Only for three stage training
    parser.add_argument("--use_3stage", action="store_true", help="Whether to use three stage training")
    parser.add_argument("--stage1_epochs", type=int, default=20, help="Number of epochs for stage 1")
    parser.add_argument("--stage2_epochs", type=int, default=30, help="Number of epochs for stage 2")
    parser.add_argument("--stage3_epochs", type=int, default=3, help="Number of epochs for stage 3")
    parser.add_argument("--cav_layer", type=str, default="layer4.0.downsample.0", help="Layer to use for CAVs")
    parser.add_argument("--intermediate_test", action="store_true", help="Whether to test the model before post-trainign")
    parser.add_argument("--lr_2", type=float, default=1e-5, help="Multiplier for stage 2 learning rate") 
    parser.add_argument("--lr_3", type=float, default=1e-5, help="Multiplier for stage 3 learning rate")
    ##LCR scheduler, currently not compatible with 3 stage training
    parser.add_argument("--weight_scheduler", action="store_true", help="Whether to use LCR scheduler")
    parser.add_argument("--scheduler_func", type=str, default="linear", help="Function to use for LCR scheduler")
    parser.add_argument("--alpha_start", type=float, default=0.2, help="Start value for LCR scheduler")
    parser.add_argument("--alpha_end", type=float, default=1, help="End value for LCR scheduler")
    parser.add_argument("--beta_start", type=float, default=0.8, help="Start value for LCR scheduler")
    parser.add_argument("--beta_end", type=float, default=0.0, help="End value for LCR scheduler")
    
    #For training on elements
    parser.add_argument("--elements", action="store_true", help="Whether to train on elements")
    parser.add_argument("--experiment_type", type=str, default="binary1concept", help="Type of experiment to run")
    parser.add_argument("--val_every_epoch", action="store_true", help="Whether to validate every epoch")
    ##For hypertuning
    #For hypertuning standard regularization
    parser.add_argument("--hypertune_standard", action="store_true", help="Whether to hypertune standard")
    parser.add_argument("--alphas", type=float, nargs='+', default=[0.2, 0.5, 1, 1.5, 2, 3], help="List of alphas to hypertune")
    parser.add_argument("--cav_recomps", type=int, nargs='+', default=[-1, 1, 2, 4], help="List of cav recomps to hypertune")
    parser.add_argument("--cav_starts", type=int, nargs='+', default=[0, 1, 2, 5], help="List of cav starts to hypertune")
    #For hypertuning smooth regularization scheduler
    parser.add_argument("--hypertune_smooth", action="store_true", help="Whether to hypertune smooth")
    parser.add_argument("--list_as", type=float, nargs='+', default=[0, 0.2, 0.5, 1], help="List of alpha starts to hypertune")
    parser.add_argument("--list_ae", type=float, nargs='+', default=[0.5, 1, 2], help="List of alpha ends to hypertune")
    parser.add_argument("--list_bs", type=float, nargs='+', default=[1, 0.75, 0.5], help="List of beta starts to hypertune")
    parser.add_argument("--list_be", type=float, nargs='+', default=[0, 0.2, 0.5, 0.7], help="List of beta ends to hypertune")
    parser.add_argument("--sched_funcs", type=str, nargs='+', default=["sin", "linear"], help="List of scheduler functions to hypertune")
    #For hypertuning CAR
    parser.add_argument("--hypertune_car", action="store_true", help="Whether to hypertune car")
    parser.add_argument("--lcr_margins", type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5, 1], help="List of ci margins to hypertune")
    
    # Get vanilla scores
    parser.add_argument("--get_vanilla_scores", action="store_true", help="Whether to get vanilla scores")
    parser.add_argument("--run_multiple_seeds", action="store_true", help="Whether to train multiple seeds")
    ## Comparison
    parser.add_argument("--test_significance", action="store_true", help="Whether compare to vanilla")
    parser.add_argument("--challenger_args", type=str, nargs ="+", default = "", help="Arguments for the challenger model, enter by name=value")
    parser.add_argument("--challenger_names", type=str, nargs ="+", default = ["1", "2"], help="Names of the challenger models")
    parser.add_argument("--seeds_file", type=str, default = "seeds.yml", help="File with seeds for training")
    # Multi model comparison
    parser.add_argument("--hypertune_staged", action="store_true", help="Hypertune staged training (3-phase)")
    parser.add_argument("--stage2_epochs_list", type=int, nargs='+', default=[1,3,5,10], help="Epoch counts to hypertune for stage 2")
    parser.add_argument("--stage3_epochs_list", type=int, nargs='+', default=[0, 1, 3, 5], help="Epoch counts to hypertune for stage 3")
    parser.add_argument("--lrs_2", type=float, nargs='+', default=[1e-5, 1e-6], help="Stage 2 LRs to hypertune")
    parser.add_argument("--lrs_3", type=float, nargs='+', default=[1e-5, 1e-6], help="Stage 3 LRs to hypertune")
    # tuning with optuna
    parser.add_argument("--optuna", action="store_true", help="Whether to use optuna for hyperparameter tuning")
    parser.add_argument("--tune_mode", type=str, default="static", choices=["static", "dynamic", "3stage"],
                        help="Mode for hyperparameter tuning: static, dynamic, or 3-stage")
    parser.add_argument("--optuna_n_trials", type=int, default=300, help="Number of trials for optuna")
    # multi-model multi-experiment comparison
    parser.add_argument("--compare_models", action="store_true",
                        help="Run five-model (no-LCR + 4 LCR funcs) benchmark")
    parser.add_argument("--experiment_types", type=str, nargs="+",
                        default=["binary1concept", "binary2concept",
                                "multiclass1concept", "multiclass3concept"],
                        help="Which Elements experiments to sweep over")
    parser.add_argument("--concept_functions", type=str, nargs="+",
                        default=["filter_cav", "pattern_cav", "rcv", "car"],
                        help="LCR variants (will be compared + the implicit no-LCR)")
    parser.add_argument("--save_results_dir", type=str, default="comparison_results",
                        help="Folder for tables / raw results / p-values")
    parser.add_argument("--optimal_params_file", type=str, default="optimal_params.yml",
                        help="Optional YAML mapping each concept_function → "
                            "its tuned hyper-parameters")
    #only for compatibility
    parser.add_argument("--spurious_fraction", type=float, default=0.5, help="only for compatibility, not used in Elements")
    args = parser.parse_args()
    args.elements = True
    args.fair_sampling = True
    print("---HARDCODED FAIR SAMPLING TO TRUE---")
    args.pretrained = True
    print("---HARDCODED PRETRAINED TO TRUE---")
    if args.model_tag not in args.save_dir:
        args.save_dir = f"{args.save_dir}/{args.model_tag}"
    print(f"Save_dir: {args.save_dir}")
    normal_training = not (args.hypertune_standard or args.hypertune_smooth or args.hypertune_car or args.hypertune_staged or args.get_vanilla_scores or args.run_multiple_seeds or args.test_significance or args.optuna)

    
    if args.hypertune_smooth:
        args.weight_scheduler = True
        # args.cavs_recompute = 1
    
    if args.hypertune_standard or args.hypertune_smooth or args.hypertune_car or args.get_vanilla_scores or args.hypertune_staged or args.optuna:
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
    elif args.run_multiple_seeds:
        print("Running multiple seeds")
        run_multiple_seeds(args, seeds)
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