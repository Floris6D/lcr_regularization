import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os
import yaml
from model_wrappers import wrap_model, ResNetWrapper
from train_utils import validate_model, test_model, train_model
from model_loader import load_pretrained_model
from dataloaders import get_dataloaders as get_dataloaders_main
from baselines.baselines_utils import get_concept_loaders
from baselines.baselines import PCBMWrapper, LinearProbeWrapper, AuxHeadWrapper
import numpy as np
import random

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def initialize_model(model, train_loader, concept_loaders):
    """
    Initialize the model by performing a forward pass with the training data.
    This is necessary to set up the model's internal state, especially for models
    that require pre-computation of certain features or layers.
    """
    batch_train = next(iter(train_loader))
    images, _ = batch_train
    images = images.to(next(model.parameters()).device)  # Move to the same device as the model
    with torch.no_grad():
        model.forward(images)  # Forward pass to initialize the model
        # Initialize concept iterators
        concept_iterators = {concept: iter(loader) for concept, loader in concept_loaders.items()}
        for concept_id, concept_iterator in concept_iterators.items():
            aux_images, aux_labels = next(concept_iterator)
            aux_images, aux_labels = aux_images.to(next(model.parameters()).device), aux_labels.to(next(model.parameters()).device)
            model.forward_aux(aux_images, concept_id=concept_id)

def train_linear_probe_with_aux(model, train_loader, val_loader, test_loader, args, device, 
                                return_mixed_performance=False, test = True, validate = True, print_flag=False):
    assert sum([test, validate, return_mixed_performance]) == 1, \
    "Exactly one of test, validate, or return_mixed_performance must be True"

    if not return_mixed_performance:
        concept_loaders = get_concept_loaders(args)
    else:
        concept_loaders, validation_concept_loaders = get_concept_loaders(args, return_split=True)
    initialize_model(model, train_loader, concept_loaders)
    
    criterion = nn.CrossEntropyLoss()
    # apply different learning rates for main model and probe heads
    # Separate parameters for different learning rates
    probe_params = [p for probe in model.probe_heads.values() for p in probe.parameters()]
    probe_param_ids = {id(p) for p in probe_params}
    main_params = [p for p in model.parameters() if id(p) not in probe_param_ids]

    optimizer = optim.Adam([
        {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": probe_params, "lr": args.lr_aux,  "weight_decay": args.weight_decay_aux}] )
    
    for epoch in range(args.epochs):
        model.train()
        concept_iterators = {concept: iter(loader) for concept, loader in concept_loaders.items()}
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model.forward(images, return_acts=False)
            loss = criterion(logits, labels)
            aux_loss =0
            for concept_id, concept_iterator in concept_iterators.items():
                try:
                    aux_images, aux_labels = next(concept_iterator)
                except StopIteration:
                    concept_iterator = iter(concept_loaders[concept_id])
                    aux_images, aux_labels = next(concept_iterator)

                aux_images, aux_labels = aux_images.to(device), aux_labels.to(device)
                aux_logits = model.forward_aux(aux_images, concept_id=concept_id)
                aux_loss += criterion(aux_logits, aux_labels) / len(concept_loaders)
            total_loss = loss + args.aux_lambda * aux_loss

            total_loss.backward()
            optimizer.step()
        if print_flag: print(f"[LinearProbe - Epoch {epoch}] Loss: {total_loss.item():.4f}")
        if test: validate_model(model, val_loader, device, args, print_flag=print_flag)
    if validate:
        _,_,_, val_ba, _ =  test_model(args, val_loader, model=model, forward_fn=model.forward, print_flag=print_flag)
        return val_ba, model
    elif return_mixed_performance:
        # Validate on main task
        main_scores  = test_model(args, val_loader, model=model, print_flag=print_flag, forward_fn=model.forward)
        main_ba = main_scores[3]
        # Validate on auxiliary tasks
        concept_bas = []
        for concept_id, concept_loader in validation_concept_loaders.items():
            print(f"Validating on auxiliary task: {concept_id}")
            concept_scores = test_model(args, concept_loader, model=model, print_flag=print_flag, forward_fn=lambda x: model.forward_aux(x, concept_id=concept_id))
            concept_ba = concept_scores[3]
            concept_bas.append(concept_ba)
        average_concept_ba = sum(concept_bas) / len(concept_bas)
        print(f"Main task balanced accuracy: {main_ba:.4f}")
        print(f"Average auxiliary task balanced accuracy: {average_concept_ba:.4f}")
        return (main_ba+average_concept_ba) / 2, model
    else:
        return None, model
    
    

def train_aux_head_with_aux(model, train_loader, val_loader, test_loader, args, 
                            device, return_mixed_performance=False, test = False, validate = True, print_flag=False):
    assert sum([test, validate, return_mixed_performance]) == 1, \
    "Exactly one of test, validate, or return_mixed_performance must be True"
    if not return_mixed_performance:
        concept_loaders = get_concept_loaders(args)
    else:
        concept_loaders, validation_concept_loaders = get_concept_loaders(args, return_split=True)
    initialize_model(model, train_loader, concept_loaders)
    criterion = nn.CrossEntropyLoss()
    # apply different learning rates for main model and probe heads
    aux_params = [p for aux in model.aux_heads.values() for p in aux.parameters()]
    aux_param_ids = {id(p) for p in aux_params}
    main_params = [p for p in model.parameters() if id(p) not in aux_param_ids]
    optimizer = optim.Adam([
        {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": aux_params, "lr": args.lr_aux,  "weight_decay": args.weight_decay_aux}])
    for epoch in range(args.epochs):
        model.train()
        concept_iterators = {concept: iter(loader) for concept, loader in concept_loaders.items()}
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            aux_loss = 0
            for concept_id, concept_iterator in concept_iterators.items():
                try:
                    aux_images, aux_labels = next(concept_iterator)
                except StopIteration:
                    concept_iterator = iter(concept_loaders[concept_id])
                    aux_images, aux_labels = next(concept_iterator)

                aux_images, aux_labels = aux_images.to(device), aux_labels.to(device)
                aux_logits = model.forward_aux(aux_images, concept_id=concept_id)
                aux_loss += criterion(aux_logits, aux_labels) / len(concept_loaders)

            total_loss = loss + args.aux_lambda * aux_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        if print_flag: print(f"[AuxHead - Epoch {epoch}] Loss: {total_loss.item():.4f}")
        if test: validate_model(model, val_loader, device, args, print_flag=print_flag)

    if validate:
        _,_,_, val_ba, _ =  test_model(args, val_loader, model=model, print_flag=True, forward_fn=model.forward)
        return val_ba , model
    elif return_mixed_performance:
        # Validate on main task
        main_scores  = test_model(args, val_loader, model=model, print_flag=True, forward_fn=model.forward)
        main_ba = main_scores[3]
        # Validate on auxiliary tasks
        concept_bas = []
        for concept_id, concept_loader in validation_concept_loaders.items():
            print(f"Validating on auxiliary task: {concept_id}")
            concept_scores = test_model(args, concept_loader, model=model, print_flag=True, forward_fn=lambda x: model.forward_aux(x, concept_id=concept_id))
            concept_ba = concept_scores[3]
            concept_bas.append(concept_ba)
        average_concept_ba = sum(concept_bas) / len(concept_bas)
        print(f"Main task balanced accuracy: {main_ba:.4f}")
        print(f"Average auxiliary task balanced accuracy: {average_concept_ba:.4f}")
        return (main_ba+average_concept_ba) / 2, model
    else:
        return None, model

def train_cbm_in_three_stages(model, train_loader, val_loader, test_loader, args, device, 
                              validate = False, test = False, print_flag = False):
    assert sum([test, validate]) == 1, \
    "Only one of test or validate must be True"
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for epoch in range(15):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images, return_acts=False)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        if print_flag: print(f"[Stage 1 - Epoch {epoch}] Loss: {loss.item():.4f}")
        if test: validate_model(model, val_loader, device, args, print_flag=print_flag)
    else:
        args.epochs = 20
        args.lr = 1e-6
        args.weight_decay = 1e-5
        model = train_model(args, train_loader, val_loader, #model=model, 
                    print_flag=print_flag, device=device,  criterion=criterion,
                    return_model=True, save_flag = False
                    )
        
        if not isinstance(model, PCBMWrapper):
            if not isinstance(model, ResNetWrapper):    
                model = ResNetWrapper(model)
            model = PCBMWrapper(model, args)
        

    
    model.change2pcbm()
    for param in model.parameters():
        param.requires_grad = False
    for param in model.prediction_head.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model.prediction_head.parameters(), lr=args.lr2, weight_decay=args.weight_decay2)
    for epoch in range(10):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, _ = model.forward(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        if print_flag: print(f"[Stage 2 - Epoch {epoch}] Loss: {loss.item():.4f}")
        if test: validate_model(model, val_loader, device, args, print_flag=print_flag)
    if args.pcbmh:
        model.change2pcbmh()
        for images, labels in train_loader:
            model.forward(images.to(device))
            break
        
        for param in model.residual_head.parameters():
            param.requires_grad = True
        for param in model.prediction_head.parameters():
            param.requires_grad = False

        optimizer = optim.Adam(model.residual_head.parameters(), lr=args.lr3, weight_decay=args.weight_decay3)
        for epoch in range(5):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits, _ = model.forward(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
            if print_flag: print(f"[Stage 3 - Epoch {epoch}] Loss: {loss.item():.4f}")
            if test: validate_model(model, val_loader, device, args, print_flag=print_flag)
    if test:
        if print_flag: print("Testing model...")
        _,_,_, test_ba ,_ = test_model(args, test_loader, model = model, print_flag= print_flag)
        torch.save(model.state_dict(), f"{args.save_dir}/cbm_trained_model.pth")
        return test_ba
    elif validate:
        if print_flag: print("Validating model...")
        _,_,_, val_ba, _  =  test_model(args, val_loader, model=model, print_flag=print_flag)
        return val_ba, model
    else:
        if print_flag: print("Training complete, no validation or testing requested.")
        return None, model
        
def run_training(args, validate=False, test=False, return_mixed_performance=False, loaders = None, print_flag = False, return_model=False):
    args.num_classes = 5 if args.experiment_type == "multiclass" else 2
    if args.model_tag:
        args.save_dir = os.path.join(args.save_dir, args.model_tag)
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "args.yml"), "w") as f:
        yaml.dump(vars(args), f)
    if loaders is None:
        train_loader, val_loader, test_loader = get_dataloaders_main(args)
    else:
        train_loader, val_loader, test_loader = loaders
        #seed all
        seed_everything(args.seed)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != 'cuda':
        print("Warning: No GPU found, using CPU for training. This will be slow.")
        raise Warning("No GPU found, using CPU for training. This will be slow.")
    base_model = load_pretrained_model(args.model_name, args.num_classes, use_pretrained=(args.starting_weights is None))

    if args.baseline_type == "pcbm":
        wrapped = wrap_model(args, base_model, args.cav_layer)
        model = PCBMWrapper(wrapped, args)
        if args.starting_weights:
            try:
                model.load_state_dict(torch.load(args.starting_weights))
            except RuntimeError:
                model.model.load_state_dict(torch.load(args.starting_weights))
        model.to(device)
        result, model =  train_cbm_in_three_stages(model, train_loader, val_loader, test_loader, args, device,
                                         test=test, validate=validate, print_flag=print_flag)

    elif args.baseline_type == "linear_probe":
        wrapped = wrap_model(args, base_model, args.cav_layer)
        model = LinearProbeWrapper(wrapped, num_classes=args.num_classes).to(device)
        result, model =  train_linear_probe_with_aux(model, train_loader, val_loader, test_loader,  args, device,
                                    return_mixed_performance=return_mixed_performance, test=test, validate=validate, print_flag=print_flag)

    elif args.baseline_type == "aux_head":
        model = AuxHeadWrapper(base_model, args, aux_output_dim=args.num_classes).to(device)
        result, model =  train_aux_head_with_aux(model, train_loader, val_loader, test_loader, args, device,
                                return_mixed_performance=return_mixed_performance, test=test, validate=validate, print_flag=print_flag)
    if return_model:
        return model
    elif validate:
        return result
    elif test:
        OG_sc = args.spurious_fraction
        #test with spurious correlation
        args.eureka = False
        _, _, _, test_ba, _ = test_model(args, test_loader, model=model, print_flag=True, forward_fn=model.forward)
        print(f"Spurious ballanced Accuracy: {test_ba:.4f}")
        #test with reverse spurious correlation
        args.eureka = True
        _, _, _, rev_test_ba, _ = test_model(args, test_loader, model=model, print_flag=True, forward_fn=model.forward)
        print(f"Reverse Spurious ballanced Accuracy: {rev_test_ba:.4f}")
        #test without spurious correlation
        args.spurious_fraction = 0.0
        _, _, _, nospur_test_ba, _ = test_model(args, test_loader, model=model, print_flag=True, forward_fn=model.forward)
        print(f"No Spurious ballanced Accuracy: {nospur_test_ba:.4f}")
        args.spurious_fraction = OG_sc
        return test_ba, rev_test_ba, nospur_test_ba

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="resnet50")
    parser.add_argument("--baseline_type", type=str, choices=["pcbm", "linear_probe", "aux_head"], required=True)
    parser.add_argument("--starting_weights", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--label_file", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--model_tag", type=str, default=None)
    parser.add_argument("--aux_data_dir", type=str, default=None)
    parser.add_argument("--aux_label_file", type=str, default=None)
    parser.add_argument("--cav_layer", type=str, default="layer4.0.downsample.0")
    #for aux 
    parser.add_argument("--lr_aux", type=float, default=1e-4, help="Learning rate for auxiliary heads")
    parser.add_argument("--aux_lambda", type=float, default=1.0)
    #onlt for pcbm
    parser.add_argument("--epochs1", type=int, default=15, help="Number of epochs for the first stage of training")
    parser.add_argument("--epochs2", type=int, default=10, help="Number of epochs for the second stage of training")
    parser.add_argument("--epochs3", type=int, default=5, help="Number of epochs for the third stage of training")
    parser.add_argument("--lr2", type=float, default=1e-4, help="Learning rate for the second stage of training")
    parser.add_argument("--lr3", type=float, default=1e-4, help="Learning rate for the third stage of training")
    parser.add_argument("--weight_decay2", type=float, default=1e-4, help="Weight decay for the second stage of training")
    parser.add_argument("--weight_decay3", type=float, default=1e-4, help="Weight decay for the third stage of training")
    # For dataloaders
    parser.add_argument("--path_sample_weights", type=str, default="class_weights_training.csv", help="Path to save class weights")
    parser.add_argument("--use_dataset_stats", type=bool, default=True, help="Whether to use dataset mean and std")
    parser.add_argument("--fair_sampling", action="store_true", default = True, help="Whether to use fair sampling")
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--spurious_stochastic", action="store_true")
    parser.add_argument("--train_ratio", type=float, default=0.75)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--path_concepts", type=str, default=None, help="Path to concepts")
    parser.add_argument("--spurious_fraction", type=float, default=0.0, help="Fraction of spurious feature")
    parser.add_argument("--experiment_type", type=str, default="binary", choices=["binary", "multiclass"], help="Type of experiment: binary or multiclass")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--dataset_name", type=str, default="APTOS", help="Name of the dataset")
    # Needed for compatibility
    parser.add_argument("--elements", type= bool, default=False, help="Whether to use elements in the dataset")
    parser.add_argument("--concept_function", type=str, default='filter_cav', help= 'used for compatibility for CAVmanager, dont need to change this')
    parser.add_argument("--recompute_interval", type=int, default=5, help="only used for compatibility, not used in this script")
    args = parser.parse_args()
    run_training(args)
