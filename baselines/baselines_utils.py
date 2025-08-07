import torch
from torch.utils.data import TensorDataset, DataLoader

from torch.utils.data import random_split

def create_balanced_shuffled_loader(pos_loader, neg_loader, batch_size=32, device='cpu', 
                                    return_split=False, val_split=0.2):
    """
    Converts two loaders into a single shuffled DataLoader with balanced positive and negative examples.
    Can return train and validation DataLoaders if return_split=True.
    """
    # Collect all samples
    pos_x = torch.cat([x for x in pos_loader], dim=0).to(device)
    neg_x = torch.cat([x for x in neg_loader], dim=0).to(device)

    pos_y = torch.ones(pos_x.size(0), dtype=torch.long, device=device)
    neg_y = torch.zeros(neg_x.size(0), dtype=torch.long, device=device)

    all_x = torch.cat([pos_x, neg_x], dim=0)
    all_y = torch.cat([pos_y, neg_y], dim=0)

    dataset = TensorDataset(all_x, all_y)

    if return_split:
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader

    # No split
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader

def get_concept_loaders(args, return_split=False):
    LCR_Manager = LCR_Manager(args)
    pos_aux_loaders = {key: value.positive_dataloader for key, value in LCR_Manager.concept_loaders.items()}
    neg_aux_loaders = {key: value.negative_dataloader for key, value in LCR_Manager.concept_loaders.items()}
    combined_loaders = {}
    final_batch_size = int(args.batch_size / len(pos_aux_loaders))
    for concept in pos_aux_loaders.keys():
        combined_loaders[concept] = create_balanced_shuffled_loader(pos_aux_loaders[concept],
                                                                    neg_aux_loaders[concept], 
                                                                    batch_size=final_batch_size,
                                                                    device="cuda" if torch.cuda.is_available() else "cpu",
                                                                    return_split=return_split, 
                                                                    val_split=1-args.train_ratio)  
    if not return_split:
        return combined_loaders
    else:
        train_loaders = {key: value[0] for key, value in combined_loaders.items()}
        val_loaders = {key: value[1] for key, value in combined_loaders.items()}
        return train_loaders, val_loaders
