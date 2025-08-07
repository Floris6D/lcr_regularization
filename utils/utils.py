import os
import csv
import matplotlib.pyplot as plt
import torch
import numpy as np
import argparse
import yaml

def load_args_from_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        args_dict = yaml.safe_load(f)
    return argparse.Namespace(**args_dict)

def save_tracker_to_csv(tracker, save_dir, model_name):
    """Save tracker dictionary to a CSV file, including batch size."""
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, f"tracker_{model_name}.csv")

    with open(file_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        
        # Write header
        writer.writerow(["Learning Rate", "Weight Decay", "Batch Size", "Epoch", "Training Loss", "Validation Accuracy", "Validation Balanced Accuracy"])
        
        # Write data
        for (lr, wd, bs), metrics in tracker.items():
            for epoch in range(len(metrics["Training Loss"])):
                writer.writerow([lr, wd, bs, epoch + 1, metrics["Training Loss"][epoch], metrics["Validation Accuracy"][epoch], metrics["Validation Balanced Accuracy"]] )
    
    print(f"Tracker data saved to {file_path}")

def load_tracker_from_csv(file_path):
    """Load tracker dictionary from a CSV file, including batch size."""
    tracker = {}

    with open(file_path, "r") as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # Skip header row

        for row in reader:
            lr, wd, bs, epoch, train_loss, val_acc, val_ba = row
            lr, wd, bs = float(lr), float(wd), int(bs)
            epoch = int(epoch)
            train_loss, val_acc, val_ba = float(train_loss), float(val_acc), float(val_ba)

            if (lr, wd, bs) not in tracker:
                tracker[(lr, wd, bs)] = {"Training Loss": [], "Validation Accuracy": [], "Validation Balanced Accuracy": []}
            
            tracker[(lr, wd, bs)]["Training Loss"].append(train_loss)
            tracker[(lr, wd, bs)]["Validation Accuracy"].append(val_acc)
            tracker[(lr, wd, bs)]["Validation Balanced Accuracy"].append(val_ba)

    print(f"Tracker data loaded from {file_path}")
    return tracker


def balanced_accuracy_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    classes = np.unique(y_true)
    recalls = []
    
    for cls in classes:
        true_positives = np.sum((y_pred == cls) & (y_true == cls))
        total_actual = np.sum(y_true == cls)

        recall = true_positives / total_actual if total_actual > 0 else 0.0
        recalls.append(recall)

    return np.mean(recalls)


def plot_hyperparameter_results(tracker, model_name, save_dir):
    """Plot training loss and validation accuracy for different hyperparameter pairs."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(f"Hyperparameter Search Results for {model_name}")
    # Plot Training Loss
    for (lr, wd, bs), metrics in tracker.items():
        epochs = list(range(1, len(metrics["Training Loss"]) + 1))
        label = f"lr={lr}, wd={wd}, bs={bs}"
        axes[0].plot(epochs, metrics["Training Loss"], label=label)

    axes[0].set_title("Training Loss over Epochs")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Plot Validation Accuracy
    for (lr, wd, bs), metrics in tracker.items():
        epochs = list(range(1, len(metrics["Validation Balanced Accuracy"]) + 1))
        label = f"lr={lr}, wd={wd}, bs={bs}"
        axes[1].plot(epochs, metrics["Validation Balanced Accuracy"], label=label)

    axes[1].set_title("Validation BA over Epochs")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"hyperparam_search_{model_name}.png"))


def plot_losses_and_accuracies(losses, accuracies, bas, accuracies2, bas2, save_dir=None, model_name=None, print_flag=True):
    """Plot losses and accuracies over epochs."""
    if save_dir is None or model_name is None:
        print("Please provide a save directory and model name.")
        print(f"Save dir: {save_dir}")
        print(f"Model name: {model_name}")
        return
    if isinstance(losses, list):
        losses = {"Total Loss": losses}
    elif not isinstance(losses, dict):
        raise ValueError("Losses should be a list or a dictionary.")
    """Plot losses and balanced accuracies below each other."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    fig.suptitle(f"Metrics for {model_name}")

    # Plot Losses
    epochs = list(range(1, len(accuracies) + 1))
    for key, loss in losses.items():
        axes[0].plot(epochs, loss, label=key)
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Plot Balanced Accuracies
    
    if len(bas2) > 0:
        axes[1].plot(epochs, bas, label="spur")
        axes[1].plot(epochs, bas2, label="(no spur)", linestyle='--')
    else:
        axes[1].plot(epochs, bas)
    axes[1].set_ylabel("Balanced Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    # Plot Balanced Accuracies
    if len(accuracies2) > 0:
        axes[2].plot(epochs, accuracies, label="spur")
        axes[2].plot(epochs, accuracies2, label="(no spur)", linestyle='--')
    else:
        axes[2].plot(epochs, accuracies)
    axes[2].set_xlabel("Epochs")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(os.path.join(save_dir, f"losses_and_accuracies_{model_name}.png"))
    if print_flag: 
        print(f"Losses and accuracies plot saved to {os.path.join(save_dir, f'losses_and_accuracies_{model_name}.png')}")
        plt.show()
    else:
        plt.close(fig)
    # Also save alll to a csv file
    with open(os.path.join(save_dir, f"losses_and_accuracies_{model_name}.csv"), "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        # Write header
        writer.writerow(["Epoch"] + list(losses.keys()) + ["Balanced Accuracy (spur)", "Balanced Accuracy (no spur)", "Accuracy (spur)", "Accuracy (no spur)"])
        
        # Write data
        for epoch in range(len(epochs)):
            row = [epoch + 1] + [get_float(losses[key][epoch]) for key in losses.keys()] + [bas[epoch], bas2[epoch], accuracies[epoch], accuracies2[epoch]]
            writer.writerow(row)


def get_float(value):
    if isinstance(value, float):
        return value
    elif isinstance(value, torch.Tensor):
        try:
            return value.item()
        except AttributeError:
            return value[0]
    else:
        float(value)