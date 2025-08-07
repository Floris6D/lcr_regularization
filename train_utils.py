import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import os
from model_loader import load_pretrained_model
from sklearn.metrics import confusion_matrix
from utils.utils import plot_losses_and_accuracies, balanced_accuracy_score
from model_wrappers import wrap_model
from lcr.lcr_creator import LCR_Manager
from lcr.lcr_loss import FilterCavDistanceLoss, SubspaceNormLoss, SubspaceCosineLoss, DBDistanceLoss
from lcr.weight_scheduler import Weight_Scheduler
from model_wrappers import ResNetWrapper, InceptionV3Wrapper, DenseNet121Wrapper


def train_one_epoch(model, train_loader, criterion, optimizer, device, args, LCR_Loss=None, 
                    LCR_Manager=None, loss_plotting=True, epoch=0, print_flag = False):
    """Train the model for one epoch."""
    model.train()
    model.to(device)
    is_wrapped = isinstance(model, (ResNetWrapper, InceptionV3Wrapper, DenseNet121Wrapper))
    if not args.elements and args.spurious_fraction > 0 : train_loader.dataset.turn_spurious_on() #make sure we train on spurious correlations
    running_loss = 0.0
    if loss_plotting:
        main_losses = []
        lcr_losses = []
    if args.use_lcrreg and epoch >= args.lcr_loss_start:
        cavs = LCR_Manager.compute_cav(model, args.model_name) 
    else:
        cavs = None
    for images, labels in train_loader:            
        labels = labels.squeeze(1) if len(labels.shape) > 1 else labels
        images, labels = images.to(device), labels.to(device)
        labels = labels.long()  
        optimizer.zero_grad()
        if not args.use_lcrreg:
            outputs = model(images, return_acts=False) if is_wrapped else model(images)
            if isinstance(outputs, tuple):
                outputs, aux_outputs = outputs
            outputs = outputs.to(device)
            if args.model_name != "inceptionv3":
                loss = criterion(outputs, labels)
            elif args.model_name == "inceptionv3":
                loss1 = criterion(outputs, labels)
                loss2 = criterion(aux_outputs, labels)
                loss = loss1 + 0.4 * loss2
        else:
            outputs= model(images, return_acts=True)
            if args.model_name != "inceptionv3":
                outputs, activations = outputs
                main_loss = criterion(outputs, labels)
            elif args.model_name == "inceptionv3":
                outputs, aux_outputs, activations = outputs
                main_loss = criterion(outputs, labels)
                aux_loss = criterion(aux_outputs, labels)
                if False: main_loss += 0.4 * aux_loss
            if epoch >= args.lcr_loss_start:
                lcr_loss = args.alpha * LCR_Loss.calc_loss(activations, cavs)
                lcr_losses.append(lcr_loss.item())
                main_loss *= args.beta
                loss = main_loss + lcr_loss
            else:
                loss = main_loss
                lcr_losses.append(0.0)
            main_losses.append(main_loss.item())                 
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    if args.use_lcrreg and epoch >= args.lcr_loss_start:
        LCR_Loss.next_epoch()
    avg_train_loss = running_loss / len(train_loader)
    losses_dir = {"Total loss": avg_train_loss}
    for name_loss, losses in zip(["Main loss (CE)", f"LCR loss ({args.losstype})"],[main_losses, lcr_losses]):
        if len(losses) == 0:
            continue
        avg_loss = sum(losses) / len(losses)
        losses_dir[name_loss] = avg_loss
    return losses_dir

def validate_model(model, val_loader, device, args, also_val_nospur = False, print_flag = False, turn_spurious_off =False):
    """Validate the model and return the accuracy."""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    spurious_call = val_loader if args.elements else val_loader.dataset
    if turn_spurious_off:
        spurious_call.turn_spurious_off()
    else:
        spurious_call.turn_spurious_on()
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]  # Unpack if model returns tuple (e.g., InceptionV3, or returning activations)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct / total
    balanced_accuracy = balanced_accuracy_score(all_labels, all_preds)
    # Compute Confusion Matrix
    conf_matrix = confusion_matrix(all_labels, all_preds)
    if print_flag:
        print("Validation confusion matrix")
        print("\n".join(["\t".join(map(str, row)) for row in conf_matrix]))
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Balanced Accuracy: {balanced_accuracy:.2f}")
    
    if also_val_nospur and (args.spurious_fraction > 0 or args.elements):
        spurious_call.turn_spurious_off()
        if args.eureka:
            if print_flag: print("+=== Validation with mismatched spurious ===+")
            spurious_call.reverse_collerations()
            nospur_acc, nospur_ba, _, _ = validate_model(model, val_loader, device, args, print_flag=print_flag, turn_spurious_off=False)
            spurious_call.default_correlations()
        else:
            if print_flag: print("+=== Validation without spurious ===+")
            nospur_acc, nospur_ba, _, _ = validate_model(model, val_loader, device, args, print_flag=print_flag, turn_spurious_off=True)
            
        return accuracy, balanced_accuracy, nospur_acc, nospur_ba
    return accuracy, balanced_accuracy, accuracy, balanced_accuracy  # Return the same values if nospur validation is not requested

def train_model(*args, safe = True, **kwargs): #overwrite to catch unstable training
    if args[0].use_3stage:
        return train_model_in_stages(*args, **kwargs)
    if safe:
        try:
            return train_model_raw(*args, **kwargs)
        except ValueError as e:
            print(f"[train_model] ValueError caught: {e}")
        except RuntimeError as e:
            print(f"[train_model] RuntimeError caught: {e}")
        except Exception as e:
            print(f"[train_model] Uncaught exception in train_model: {e}")
        
        # Handle failed training with fallback output
        if kwargs.get("return_stats", False):
            print("[train_model] Returning dummy stats due to failure")
            return {
                "losses": {},
                "val_accs": [0.0],
                "val_BAs": [0.0],
                "val_BAs_nospur": [0.0],
                "val_accs_nospur": [0.0],
                "best_val_ba_nospur": 0.0,
                "last_val_ba_nospur": 0.0
            }
        return None
    else:
        return train_model_raw(*args, **kwargs)


def train_model_raw(args, train_loader, val_loader, save_flag = True, return_stats = False, print_flag = False, return_model = False, model=None, **kwargs):
    filename  =f'training_{args.model_name}.log'
    i=1
    while os.path.exists(filename):
        filename = f'training_{args.model_name}_{i}.log'
        i+=1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LCR_Manager = LCR_Manager(args=args) if args.use_lcrreg else None
    if not model:
        model = load_pretrained_model(args.model_name, args.num_classes, use_pretrained=(args.starting_weights is None))
    if args.use_lcrreg:
            model = wrap_model(args, model, layers = args.cav_layer).to(device)
    if not args.starting_weights is None:
        try:
            model.load_state_dict(torch.load(args.starting_weights, weights_only=False))
        except RuntimeError:
            # If the model is wrapped, but the state dict is unwrapped, load the state dict from the wrapped model
            model.model.load_state_dict(torch.load(args.starting_weights, weights_only=False))
        if print_flag: print(f"Sucesfully loaded starting weights from {args.starting_weights}")
        
    model.to(device)
    
    if args.model_tag is None:
        save_path = os.path.join(args.save_dir, f"{args.model_name}_best.pth")
        if not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)
    else:
        save_path = os.path.join(args.save_dir, f"{args.model_name}_{args.model_tag}.pth")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
   
    best_val_ba = 0.0
    patience_counter = 0
    losses = {}
    val_BAs = []
    val_accs =[]
    val_BAs_nospur = []
    val_accs_nospur = []
    last_lr_update =0

    if args.losstype == "distance":
        LCR_Loss = FilterCavDistanceLoss(save_flag=True, plot_dir=args.save_dir, margin=args.lcr_margin)
    elif args.losstype == "subspace":
        LCR_Loss = SubspaceNormLoss(save_flag=True, plot_dir=args.save_dir, margin=args.lcr_margin)
    elif args.losstype == "cosine":
        LCR_Loss = SubspaceCosineLoss(save_flag=True, plot_dir=args.save_dir)
    else:
        raise ValueError(f"Unknown LCR loss type: {args.losstype}. Choose from 'distance', 'subspace', or 'cosine'.")
    
    if args.weight_scheduler:
        weight_scheduler = Weight_Scheduler(args)
        
    if args.concept_function == "car":
        if args.losstype!= "distance":
            print(f"Warning: LCR loss type {args.losstype} is not compatible with CAR. Using distance instead.")
            args.losstype = "distance"
        LCR_Loss = DBDistanceLoss(margin = args.lcr_margin)

    for epoch in range(args.epochs):
        if print_flag: print(f"Epoch: {epoch+1}/{args.epochs}")
        if args.weight_scheduler:
            args.alpha, args.beta = weight_scheduler.next()
            if print_flag: print(f"alpha: {args.alpha:.3f}, beta: {args.beta:.3f}")

        loss_dir = train_one_epoch(model, train_loader, criterion, optimizer, device, 
                                   args, LCR_Loss=LCR_Loss, LCR_Manager=LCR_Manager, epoch=epoch, print_flag=print_flag)
        
        if print_flag: print(f"Training Loss: {loss_dir['Total loss']:.4f}")
        for name_loss, loss in loss_dir.items():
            if name_loss in losses:
                losses[name_loss].append(loss)
            else:
                losses[name_loss] = [loss]
        # Validation
        if args.val_every_epoch or epoch == args.epochs - 1:
            val_metrics = validate_model(model, val_loader, device, args, also_val_nospur=args.also_val_nospur, print_flag = print_flag)
            val_acc, val_ba = val_metrics[0], val_metrics[1]
            if args.also_val_nospur:
                val_acc_nospur, val_ba_nospur = val_metrics[2], val_metrics[3]
                if print_flag:
                    print(f"Validation Accuracy (no spurious): {val_acc_nospur:.2f}%")
                    print(f"Validation Balanced Accuracy (no spurious): {val_ba_nospur:.2f}")
                val_BAs_nospur.append(val_ba_nospur)
                val_accs_nospur.append(val_acc_nospur)
            else:
                val_BAs_nospur.append(val_ba)
                val_accs_nospur.append(val_acc)
            val_BAs.append(val_ba)
            val_accs.append(val_acc)
        
            # Early stopping
            if val_ba > best_val_ba and args.val_every_epoch:
                best_val_ba = val_ba
                patience_counter = 0
                if save_flag:
                    torch.save(model.state_dict(), save_path)
                if print_flag: 
                    print(f"best val @ epoch {epoch+1}")
                    if save_flag: print(f"Saving model to {save_path}")
            elif args.val_every_epoch:
                patience_counter += 1
                if print_flag: print(f"patience counter: {patience_counter}")
                if patience_counter >= args.lr_patience and epoch - last_lr_update >= args.lr_patience and args.lr > 1e-6 and args.lr_patience > 0:
                    last_lr_update = epoch
                    if print_flag: print(f"Reducing learning rate to {args.lr/10}")
                    args.lr /= 10
                    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

                if patience_counter >= args.patience and epoch >= args.min_epochs:
                    if print_flag: print(f"Early stopping triggered @ epoch {epoch+1}")
                    break
        
    if args.val_every_epoch:
        plot_losses_and_accuracies(losses, val_accs, val_BAs, val_BAs_nospur, val_accs_nospur,  save_dir=args.save_dir, model_name=args.model_name, print_flag=print_flag)
    else: 
        #accuary metrics are only single entry in list, so we need to multiply by epochs
        #to not break plotting
        val_accs = val_accs * args.epochs
        val_BAs = val_BAs * args.epochs
        val_BAs_nospur = val_BAs_nospur * args.epochs
        val_accs_nospur = val_accs_nospur * args.epochs
        plot_losses_and_accuracies(losses, val_accs, val_BAs, val_BAs_nospur, val_accs_nospur,  save_dir=args.save_dir, model_name=args.model_name, print_flag=print_flag)
    LCR_Loss.plot_distances()
    if return_model:
        if print_flag: print(f"Returning model")
        model.train()
        return model
    if return_stats:
        print({"losses": losses,
                "val_accs": val_accs,
                "val_BAs": val_BAs,
                "val_BAs_nospur": val_BAs_nospur,
                "val_accs_nospur": val_accs_nospur,
                "best_val_ba_nospur": max(val_BAs_nospur) ,
                "last_val_ba_nospur": val_BAs_nospur[-1] })
        return {"losses": losses,
                "val_accs": val_accs,
                "val_BAs": val_BAs,
                "val_BAs_nospur": val_BAs_nospur,
                "val_accs_nospur": val_accs_nospur,
                "best_val_ba_nospur": max(val_BAs_nospur),
                "last_val_ba_nospur": val_BAs_nospur[-1]}
    if args.return_best_model or True:
        print("Returning best model path: " + save_path)
        return save_path 
    else:

        save_path_last = save_path.replace(".pth", "_last.pth")
        if save_flag: 
            print(f"useing last model, and saving to {save_path_last}")
            torch.save(model.state_dict(), save_path_last)
            
        return save_path_last

def test_model(args, test_loader, save_path=None, model=None, print_flag=False, forward_fn = None):
    assert test_loader is not None, "test_loader must be provided"
    assert save_path is not None or model is not None, "save_path or model must be provided"
    assert not (save_path and model), "Only one of save_path or model should be provided"
    """Evaluate the model on the test dataset."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.intermediate_test = True
    if not args.elements:
        if args.spurious_fraction> 0: 
            if not args.eureka:
                test_loader.dataset.turn_spurious_on() #make sure we test without spurious correlations
            else:
                test_loader.dataset.reverse_collerations() #make sure we test with mismatched spurious correlations
        else:
            test_loader.dataset.turn_spurious_off()
    if model is None:
        model = load_pretrained_model(args.model_name, test_loader.dataset.num_classes, use_pretrained=False)
        nested_state_dict = torch.load(save_path, weights_only=False)
        state_dict = {k.replace("model.", ""): v for k, v in nested_state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict)
        print(f"Loaded model from {save_path} with {len(state_dict)} keys, {len(model.state_dict())} in model")
        if missing:
            print(f"amount of missing keys: {len(missing)}")
        if unexpected:
            print(f"amount of unexpected keys: {len(unexpected)}")
            
    model.to(device)
    model.eval()
    if forward_fn is None:
        forward_fn = model.forward
    criterion = nn.CrossEntropyLoss()
    test_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device).long()
            outputs = forward_fn(images)
            if len(outputs) == 2:
                outputs, _ = outputs
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_test_loss = test_loss / len(test_loader)
    test_accuracy = 100 * correct / total
    conf_matrix = confusion_matrix(all_labels, all_preds)
    balanced_accuracy = balanced_accuracy_score(all_labels, all_preds)
    if print_flag:
        print("\n".join(["\t".join(map(str, row)) for row in conf_matrix]))
        print(f"Test Loss: {avg_test_loss:.4f}, Accuracy: {test_accuracy:.2f}%")
        print(f"Balanced Accuracy: {balanced_accuracy:.3f}")
    return all_preds, all_labels, test_accuracy, balanced_accuracy, conf_matrix



def get_stage1_save_path(args):
    if args.model_tag is None:
        return os.path.join(args.save_dir, f"{args.model_name}_stage1_seed{args.seed}.pth")
    else:
        return os.path.join(args.save_dir, f"{args.model_name}_{args.model_tag}_stage1_seed{args.seed}.pth")

def train_model_in_stages(args, train_loader, val_loader,  test_loader=None, print_flag = False, return_only_metric=True, **kwargs):
    args.intermediate_test = True
    if args.intermediate_test and test_loader is None:
        raise ValueError("test_loader must be provided if alsotest is True")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if print_flag: print(f"Device: {device}")
    if "cpu" in device.type:
        print(30*"#\n")
        print(30*"WARNING: Using CPU for training. This may be slow.\n")
        print(30*"#\n")
    
    if args.model_tag is None:
        save_path = os.path.join(args.save_dir, f"{args.model_name}_Vtest.pth")
    else:
        save_path = os.path.join(args.save_dir, f"{args.model_name}_{args.model_tag}.pth")
        
    # Setup logging
    model = load_pretrained_model(args.model_name, train_loader.dataset.num_classes, use_pretrained=args.starting_weights is None)
    model = model.to(device)

    if args.starting_weights is not None:
        try:
            model.load_state_dict(torch.load(args.starting_weights, weights_only=False))
        except RuntimeError:
            model.model.load_state_dict(torch.load(args.starting_weights, weights_only=False))
        if print_flag:  print(f"Sucesfully loaded starting weights from {args.starting_weights}")
    else:
        if print_flag: print(f"Using pretrained weights for {args.model_name}")
    criterion = nn.CrossEntropyLoss()
    LCR_Loss = FilterCavDistanceLoss(save_flag=True, plot_dir=args.save_dir, margin=args.lcr_margin)
    LCR_Manager = LCR_Manager(args=args)

    # === STAGE 1: Train on CE only ===
    stage1_save_path = get_stage1_save_path(args)
    if os.path.exists(stage1_save_path):
        if print_flag: print(f"Stage 1 model already exists at {stage1_save_path}, loading instead of training.")
        model.load_state_dict(torch.load(stage1_save_path))
    else:
        if print_flag:  print("=== STAGE 1: Training with CE loss only ===")
        args.use_lcrreg = False
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for epoch in range(args.stage1_epochs):
            if print_flag: print(f"Epoch {epoch+1}/{args.stage1_epochs}")
            train_one_epoch(model, train_loader, criterion, optimizer, device, args, epoch=epoch, print_flag=print_flag)
            # validate_model(model, val_loader, device, args, also_val_nospur=True, print_flag=print_flag)

    # === STAGE 2: Train on CAV distance loss only ===
    if print_flag: print("=== STAGE 2: Training with CAV-based distance loss ===")
    model = wrap_model(args, model, layers=[args.cav_layer]).to(device)
    LCR_Manager.compute_cav(model, args.model_name)

    # Freeze all layers except before cav_layer
    freeze = False
    for name, param in model.named_parameters():
        param.requires_grad = not freeze
        if args.cav_layer in name:
            freeze = True
    args.lr =args.lr_2
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    args.use_lcrreg = True
    args.beta = 0.0  # disable CE loss
    args.lcr_loss_start = 0
    args.lr_patience = -1  # disable learning rate patience
    #wrap the model
    if print_flag: print(f"Using learning rate: {args.lr}")    
    args.recompute_interval = 1 
    for epoch in range(args.stage2_epochs):
        if print_flag: print(f"Epoch {epoch+1}/{args.stage2_epochs}")
        train_one_epoch(model, train_loader, criterion, optimizer, device, args, LCR_Loss=LCR_Loss, 
                        LCR_Manager=LCR_Manager, epoch=epoch, print_flag = print_flag)
        # validate_model(model, val_loader, device, args, also_val_nospur=True, print_flag=print_flag)
        
    # === STAGE 3: Fine-tune final layer with CE ===
    args.lr = args.lr_3
    if print_flag: 
        print("\n\n=== STAGE 3: Fine-tuning with CE loss only ===")
        print(f"Using learning rate: {args.lr}")
    freeze = True
    for name, param in model.named_parameters():
        param.requires_grad = not freeze
        if args.cav_layer in name:
            freeze = False


    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    args.use_lcrreg = False
    for epoch in range(args.stage3_epochs):
        if print_flag:  print(f"Epoch {epoch+1}/{args.stage3_epochs}")
        train_one_epoch(model, train_loader, criterion, optimizer, device, args, epoch=epoch, print_flag=print_flag)
        # validate_model(model, val_loader, device, args, also_val_nospur=True, print_flag=print_flag)

    
    if print_flag: 
        print("=== Final test ===")
        print(f"Testing the model after post-training")
    #Save the model to final_path
    final_preds, final_labels,final_test_accuracy, final_balanced_accuracy, final_conf_matrix = test_model(args, test_loader, save_path=None, model=model, print_flag=False)
    if return_only_metric: return {"last_val_ba_nospur": final_balanced_accuracy}
    final_path = save_path.replace(".pth", "_final.pth")
    if not return_only_metric:
        torch.save(model.state_dict(), final_path)
    final_df = pd.DataFrame({'label': final_labels, 'pred': final_preds})
    stage3_path = os.path.join(args.save_dir,"stage3_preds.csv")
    final_df.to_csv(stage3_path, index=False)
        #Also print intermediate results again
        # if print_flag: 
        #     print(f" +++ Intermediate test results +++")
        #     print("\n".join(["\t".join(map(str, row)) for row in int_conf_matrix]))
        # balanced_accuracy = balanced_accuracy_score(int_labels, int_preds)
        # print(f" Accuracy: {int_test_accuracy:.2f}%")
        # if print_flag: 
        #     print(f"Balanced Accuracy: {balanced_accuracy*100:.3f}%")
        #     # Difference in results
        #     print(f" +++ Difference in results +++")
        #     print(f"Accuracy improvement: {final_test_accuracy-int_test_accuracy:.2f}%")
        #     print(f"Balanced accuracy improvement: {(final_balanced_accuracy-int_balanced_accuracy)*100:.2f}%")
            
        #     print(f"Confusion matrix difference:")
        #     diff_matrix = np.array(final_conf_matrix) - np.array(int_conf_matrix)
        #     print("\n".join(["\t".join(map(str, row)) for row in diff_matrix]))

        # plot_matplotlib_sankey(stage1_path=stage1_path, 
        #                        stage3_path=stage3_path, 
        #                        save_path=os.path.join(args.save_dir,"sankey_diagram.png"))

    if args.return_best_model and False: ##TODO: fix this, but ok for now
        return save_path
    else:
        print(f"using last model, and saving to {final_path}")
        torch.save(model.state_dict(), final_path)
        
        return final_path
    
def optuna_objective(trial, args, seeds, train_loader=None, val_loader=None, test_loader=None):
    import copy
    import gc
    args = copy.deepcopy(args)
    args.lr = trial.suggest_float("lr", 1e-6, 1e-3, log=True)
    args.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    args.epochs = trial.suggest_int("epochs", 5, 25)
    if args.use_lcrreg:
        # Hyperparameter for all ci trials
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

       

        # Run training
        if args.tune_mode == "3stage":
            stats = train_model_in_stages(
                args, train_loader, val_loader=None, test_loader=val_loader,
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


def run_optuna(args, seeds, n_trials=100):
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
     # Get data
    from dataloaders import get_dataloaders

    train_loader, val_loader, test_loader = get_dataloaders(args)
    study.optimize(lambda trial: optuna_objective(trial, args, seeds, train_loader=train_loader, val_loader=val_loader), n_trials=n_trials)

    print(f"Best trial for {args.tune_mode}:")
    print(study.best_trial)

    joblib.dump(study, storage_path)
    print(f"Study saved to {storage_path}")

    #Get the best models, and train the best model with the best hyperparameters
    best_trial = study.best_trial
    best_params = best_trial.params
    print(f"Best parameters: {best_params}")
    for key, value in best_params.items():
        setattr(args, key, value)
    print(f"Updated args with best parameters: {args}")
    # Train the best model with the best hyperparameters on spurious
    best_model_path = train_model(
        args, train_loader, val_loader,
        save_flag=True, return_stats=False, print_flag=True
    )
    print(f"Best model saved to {best_model_path}")
    #test on spurious
    args.eureka = False
    _,_,_,test_ba_spur,_ = test_model(
        args, test_loader, save_path=best_model_path, model=None, print_flag=True
    )
    #test on reversed spurious
    args.eureka = True
    _,_,_,test_ba_revspur,_ = test_model(
        args, test_loader, save_path=best_model_path, model=None, print_flag=True
    )

    #test on no spurious
    args.spurious_fraction = 0
    _,_,test_ba_nospur,_,_ = test_model(
        args, test_loader, save_path=best_model_path, model=None, print_flag=True
    )
    return test_ba_spur, test_ba_revspur, test_ba_nospur
