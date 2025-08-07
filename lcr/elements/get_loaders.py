try:    
    from get_dataset import SwitchableDataLoader, squares_dataset, circle_or_square_dataset, count_shape_dataset, single_shape_per_image_dataset
except ImportError:
    from lcr.elements.get_dataset import SwitchableDataLoader, squares_dataset, circle_or_square_dataset, count_shape_dataset, single_shape_per_image_dataset

from torch.utils.data import DataLoader

def get_dataloaders_spurious_squares(batch_size, seed):
    train_set = squares_dataset(squares_always_stripes=True, seed = seed)
    val_set = squares_dataset(val=True, squares_always_stripes=True, seed = seed*2)
    test_set = squares_dataset(val=True, squares_always_stripes=False, seed = seed*3)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # here the variable naming can be confusing, by testing on each epoch to observe behavior
    # when doing actual testing, we only look at the last of non-spurious, which then serves as a test set
    # this works since we randomly generate the data each time, and therefore have different test and validation sets
    val_loader = SwitchableDataLoader(test_loader, val_loader, start_spurious=True)
    return train_loader, val_loader, test_loader

def get_dataloaders_spurious_circle_or_square(batch_size, seed):
    train_set = circle_or_square_dataset(always_striped=True, seed=seed)
    val_set = circle_or_square_dataset(val=True, always_striped=True, seed=seed*2)
    test_set = circle_or_square_dataset(val=True, always_striped=False, seed=seed*3)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    val_loader = SwitchableDataLoader(test_loader, val_loader, start_spurious=True)
    
    return train_loader, val_loader, test_loader


def get_dataloaders_square_multiclass(batch_size, seed):
    train_set = count_shape_dataset(seed=seed, target_always_striped = True, n_per_class=100)
    val_set = count_shape_dataset(val=True, seed=seed*2, target_always_striped = True, n_per_class=300)
    test_set = count_shape_dataset(val=True, seed=seed*3, target_always_striped = False, n_per_class=300)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    val_loader = SwitchableDataLoader(test_loader, val_loader, start_spurious=True)

    return train_loader, val_loader, test_loader

def get_dataloaders_multiple_shapes(batch_size, seed):
    train_set = single_shape_per_image_dataset(seed=seed, texture_by_class= True)
    val_set = single_shape_per_image_dataset(val=True, seed=seed*2, texture_by_class = True)
    test_set = single_shape_per_image_dataset(val=True, seed=seed*3, texture_by_class = False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    val_loader = SwitchableDataLoader(test_loader, val_loader, start_spurious=True)

    return train_loader, val_loader, test_loader

def get_dataloaders(dataset_type, **kwargs):
    choice_dict = {
        'binary1concept': get_dataloaders_spurious_squares,
        'binary2concept': get_dataloaders_spurious_circle_or_square,
        'multiclass1concept': get_dataloaders_square_multiclass,
        'multiclass3concept': get_dataloaders_multiple_shapes
    }
    if dataset_type not in choice_dict:
        raise ValueError(f"Dataset type {dataset_type} not recognized. Available types: {list(choice_dict.keys())}")
    return choice_dict[dataset_type](**kwargs)

if __name__ == "__main__":
    #check the sizes of all dataloaders:
    for dataset_type in ['binary1concept', 'binary2concept', 'multiclass1concept', 'multiclass3concept']:
        train_loader, val_loader, test_loader = get_dataloaders(dataset_type, batch_size=32, seed=0)
        print(f"Dataset: {dataset_type}")
        print(f"Train size: {len(train_loader.dataset)}")
        print(f"Val size: {len(val_loader.dataset)}")
        print(f"Test size: {len(test_loader.dataset)}")