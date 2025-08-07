import os 
import numpy as np
from torch.utils.data import Dataset, DataLoader #,
from PIL import Image
from lcr.concept_utils import compute_SVM_CAV, compute_pattern_cav_simplefied, compute_RCV, compute_CAR
import torch
from lcr.local_dataloaders import get_transforms
from lcr.rcv_loader import get_rcv_loader
from lcr.elements.get_dataset import get_concept, count_shape_dataset
import optuna
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import pandas as pd


LCR_RECOMP_BATCHES = 2

def get_mean_std(data_paths):
    data_path = data_paths[0]
    for _ in range(3):
        data_path = os.path.dirname(data_path)
    path_data_stats = os.path.join(data_path, "data_stats.csv")
    data_stats = pd.read_csv(path_data_stats)
    mean = data_stats["mean"].values
    std = data_stats["std"].values
    return mean, std


class AuxDataset(Dataset):
    def __init__(self, data_paths, transform=None, args=None):
        self.data_paths = data_paths
        #dir with normalization should be two levels up from the data_paths
        # example data/positive/MA/1.png then we should have data/data_stats.csv
        mean, std = get_mean_std(data_paths)        
        if transform is None:
            self.transform = get_transforms(args, mean, std)
        else:
            self.transform = transform

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):
        # Load the image using PIL
        img = Image.open(self.data_paths[idx]).convert("RGB")
        # Apply transformations if provided
        if self.transform:
            img = self.transform(img)
        return img

class Concept_Loader():
    def __init__(self, concept_type, args=None, print_flag = False):
        self.concept_type = concept_type
        self.args = args
        if args.dataset_name.lower() == "elements" or args.elements:
            if args.concept_function == "rcv":
                count_dataset = count_shape_dataset(target_shape=concept_type, n_per_class = 100)
                self.dataloader = DataLoader(count_dataset, batch_size=args.batch_size, shuffle=True)
            else:
                positive_dataset, negative_dataset = get_concept(concept_type)
                self.positive_dataloader = DataLoader(positive_dataset, batch_size=args.batch_size, shuffle=True)
                self.negative_dataloader = DataLoader(negative_dataset, batch_size=args.batch_size, shuffle=True)
        else:
            if args.concept_function == "rcv":
                path_data_stats = os.path.join(args.path_concepts, "data_stats.csv")
                data_stats = pd.read_csv(path_data_stats)
                mean = data_stats["mean"].values
                std = data_stats["std"].values
                transforms = get_transforms(args, mean, std)
                self.dataloader = get_rcv_loader(args, concept_type, transform=transforms)
            else:
                concept_path = args.path_concepts
                positive_paths_unsorted = [os.path.join(concept_path, "positive", concept_type, f) for f in os.listdir(os.path.join(concept_path, "positive",concept_type))]
                positive_paths_unsorted = [f for f in positive_paths_unsorted if f.split("/")[-1].split(".")[0].isdigit()]
                positive_paths = sorted(positive_paths_unsorted, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                negative_paths_unsorted = [os.path.join(concept_path, "negative", concept_type, f) for f in os.listdir(os.path.join(concept_path, "negative",concept_type))]
                negative_paths_unsorted = [f for f in negative_paths_unsorted if f.split("/")[-1].split(".")[0].isdigit()]
                negative_paths = sorted(negative_paths_unsorted, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.positive_dataloader = self.get_dataloader(positive_paths)
                self.negative_dataloader = self.get_dataloader(negative_paths)
        self.cavs_layerwise = None
        self.evaluations = []
        self.car_params = {}
        function_dict = {"filter_cav": compute_SVM_CAV,
                         "pattern_cav":compute_pattern_cav_simplefied,
                         "rcv": compute_RCV,
                         "car": compute_CAR
        }
        self.concept_function = args.concept_function
        try:
            self.forward = function_dict[args.concept_function.lower()] 
        except KeyError:
            raise ValueError(f"Concept function {args.concept_function} not supported. Please choose from {list(function_dict.keys())}")

    def get_dataloader(self, data_path, batch_size=64, shuffle=False):
        dataset = AuxDataset(data_path, args=self.args)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)
    
    def get_acts(self, model, images):
        out = model(images)
        activations = out[-1]
        activations = {layer: acts.detach().cpu().numpy() for layer, acts in activations.items()}
        return activations

    def compute_lcr(self, model, model_name, evaluate  = True, use_single_iter = True):
        if not self.concept_function =="filter_cav":
            evaluate = False 
            # Evaluation only implemented for filter_cav
        if self.concept_function == "rcv":
            return self.compute_rcv(model, model_name, evaluate, use_single_iter)
        elif self.concept_function in ("filter_cav", "pattern_cav", "car"):
            return self.compute_lcr_binary(model, model_name, evaluate, use_single_iter)
        else: 
            raise ValueError(f"Concept function <{self.concept_function}> not supported. Please choose from filter_cav, pattern_cav, rcv, car")

    def compute_lcr_binary(self, model, model_name, evaluate  = False, use_single_iter = False):
        if self.concept_function == "car":
            # Code will run, but not experimented with yet
            # self.car_params = self.get_car_params(model, model_name)
            self.car_params = {"kernel": "rbf", "C":1, "gamma":1}
        device = "cuda" if torch.cuda.is_available() else "cpu"

        positive_iterator = iter(self.positive_dataloader)
        negative_iterator = iter(self.negative_dataloader)
        acts_concept = {}
        acts_random = {}
        lcr_recomp_batches = LCR_RECOMP_BATCHES
        for positive_data, negative_data in zip(positive_iterator, negative_iterator):
            lcr_recomp_batches -= 1
            if isinstance(positive_data, (tuple, list)) and len(positive_data) == 2:
                positive_images, _ = positive_data
                negative_images, _ = negative_data
            else:
                positive_images = positive_data
                negative_images = negative_data
            positive_images = positive_images.to(device)
            negative_images = negative_images.to(device)
            
            act_concept = self.get_acts(model, positive_images )
            act_random = self.get_acts(model, negative_images )
            for layer in act_concept.keys():
                if layer not in acts_concept:
                    acts_concept[layer] = act_concept[layer]
                    acts_random[layer] = act_random[layer]
                else:
                    acts_concept[layer] = np.concatenate((acts_concept[layer], act_concept[layer]), axis=0)
                    acts_random[layer] = np.concatenate((acts_random[layer], act_random[layer]), axis=0)
            if use_single_iter or lcr_recomp_batches == 0:
                break
        cavs_layerwise = {}
        for layer in acts_concept.keys():
            cavs_layerwise[layer] = self.forward(acts_concept = acts_concept[layer], 
                                                        acts_random = acts_random[layer], 
                                                        return_decision_boundary=True, 
                                                        params = {"kernel": "rbf", "C":1, "gamma":1} if self.concept_function == "car" else None) #hardcoded values in
        self.cavs_layerwise = cavs_layerwise
        if evaluate:  
            pos_batch = next(positive_iterator).to(device)
            neg_batch = next(negative_iterator).to(device) 
            self.evaluate_cav(model, model_name, pos_batch, neg_batch)
        return cavs_layerwise        

    def get_car_params(self, model, model_name):
        """
        Performs hyperparameter tuning using Optuna for the CAR SVM classifier.
        Returns a dict mapping each layer to its trained SVC and best params.
        """
        raise NotImplementedError("CAR parameter tuning working code-wise, but not reccomended for use, very low internal eccuracy scores, implemented for this concept type.")
        import optuna
        from sklearn.svm import SVC
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score
        print("Tuning CAR parameters using Optuna...")
        import time
        start_time = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Gather activations for positive and negative examples
        pos_iter = iter(self.positive_dataloader)
        neg_iter = iter(self.negative_dataloader)
        pos_acts = {}
        neg_acts = {}
        batches_to_collect = 3  # collect from 3 batches

        for _ in range(batches_to_collect):
            try:
                pos_imgs = next(pos_iter)
                neg_imgs = next(neg_iter)
            except StopIteration:
                break
            pos_imgs = pos_imgs.to(device)
            neg_imgs = neg_imgs.to(device)
            pos_batch_acts = self.get_acts(model, pos_imgs)
            neg_batch_acts = self.get_acts(model, neg_imgs)
            for layer, acts in pos_batch_acts.items():
                arr_pos = acts.reshape(acts.shape[0], -1)
                arr_neg = neg_batch_acts[layer].reshape(neg_batch_acts[layer].shape[0], -1)
                pos_acts.setdefault(layer, []).append(arr_pos)
                neg_acts.setdefault(layer, []).append(arr_neg)

        # Concatenate collected arrays
        for layer in pos_acts:
            pos_acts[layer] = np.concatenate(pos_acts[layer], axis=0)
            neg_acts[layer] = np.concatenate(neg_acts[layer], axis=0)

        car_params = {}
        # Tune SVC per layer
        for layer, X_pos in pos_acts.items():
            X_neg = neg_acts[layer]
            X = np.vstack((X_pos, X_neg))
            y = np.hstack((np.ones(len(X_pos)), np.zeros(len(X_neg))))
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.3, stratify=y, random_state=42
            )
            # Objective for Optuna
            def objective(trial):
                kernel = trial.suggest_categorical('kernel', ['rbf'])#,'poly','sigmoid'])
                C = trial.suggest_float('C', 1e-3, 1e3, log=True)
                gamma = trial.suggest_float('gamma', 1e-3, 1e3, log=True)
                clf = SVC(kernel=kernel, C=C, gamma=gamma)
                clf.fit(X_train, y_train)
                preds = clf.predict(X_val)
                return accuracy_score(y_val, preds)
            
            optuna.logging.set_verbosity(optuna.logging.CRITICAL)
            study = optuna.create_study(direction='maximize')
            study.optimize(objective, n_trials=50, show_progress_bar=False)
            best = study.best_params
            # Retrain on full data
            final_clf = SVC(**best)
            final_clf.fit(X, y)
            car_params[layer] = {
                'classifier': final_clf,
                'kernel': best['kernel'],
                'C': best['C'],
                'gamma': best['gamma']
            }
        print(f"CAR parameter tuning completed in {time.time() - start_time:.2f} seconds.")
        return car_params


    
    def compute_rcv(self, model, model_name, use_single_iter = False):
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        iterator = iter(self.dataloader)
        acts_concept = {}
        list_labels = []
        ITER = 2
        for data in iterator:
            ITER -= 1
            images, labels = data
            if not isinstance(labels, (list, tuple)):
                list_labels.extend(list(labels.detach().cpu().numpy()))
            elif isinstance(labels, list) :
                list_labels.extend(labels)
            images = images.to(device)
            act_concept = self.get_acts(model, images)
            for layer in act_concept.keys():
                if layer not in acts_concept:
                    acts_concept[layer] = act_concept[layer]
                else:
                    acts_concept[layer] = np.concatenate((acts_concept[layer], act_concept[layer]), axis=0)
            if use_single_iter or ITER == 0:
                break
        # Compute the concept direction
        cavs_layerwise = {}
        for layer in acts_concept.keys():
            # Compute the concept direction
            cavs_layerwise[layer] = self.forward(acts_concept[layer], list_labels)
        self.cavs_layerwise = cavs_layerwise
        return cavs_layerwise
    
    def evaluate_cav(self, model, model_name, pos_batch, neg_batch, printflag=True):
        print("WARNING: ensure dataloaders have sufficient data to evaluate CAVs, otherwise they will be evaluated on their own training data, which does not accurately reflect coherence.")
        # Get activations of concepts that the CAV was NOT trained on
        acts_concept = self.get_acts(model, pos_batch)
        acts_random = self.get_acts(model, neg_batch)
        bs = pos_batch.shape[0]
        #Evaluate the amount of correctly classified images
        performance = {}
        if printflag:
            print("=="*40)
            print(f"Evaluating CAVs for {self.concept_type}")
        for layer in acts_concept.keys():
            cav = self.cavs_layerwise[layer]
            cav_vector, bias = cav
            #print shape of the activations and vectors
            pos_dist = np.einsum("ba,a->b",acts_concept[layer].reshape(bs, -1), cav_vector) + bias
            neg_dist = np.einsum("ba,a->b", acts_random[layer].reshape(bs, -1), cav_vector) + bias
            correct_pos = np.sum(pos_dist > 0)
            correct_neg = np.sum(neg_dist < 0)
            if printflag:
                print(f"Layer: {layer}")
                print(f"Correctly classified POS: {correct_pos}/{pos_batch.shape[0]}")
                print(f"Correctly classified NEG: {correct_neg}/{neg_batch.shape[0]}")
                print(f"Total accuracy: {(correct_pos + correct_neg)/(pos_batch.shape[0] + neg_batch.shape[0])*100} % ")
            performance[layer] = (correct_pos/pos_batch.shape[0], correct_neg/neg_batch.shape[0])
        self.evaluations.append(performance)
        if printflag:
            print("=="*40)
        if len(self.evaluations) == 1:
            self.plot_first_evaluation()
    
    def plot_first_evaluation(self):
        import matplotlib.pyplot as plt

        if not self.evaluations:
            print("No evaluations to plot.")
            return

        # Grab only the first evaluation dict
        first_eval = self.evaluations[0]

        layers = list(first_eval.keys())
        pos_accuracies = [first_eval[layer][0] for layer in layers]
        neg_accuracies = [first_eval[layer][1] for layer in layers]
        accuracies = [(pos_accuracies[i] + neg_accuracies[i])/2 for i in range(len(layers))]
        # Optional style for a light grid
        plt.style.use('ggplot')

        fig, ax = plt.subplots(figsize=(12, 6))
        # Plot the accuracies
        # ax.plot(layers, pos_accuracies, linestyle = '--', label='Positive Accuracy')
        # ax.plot(layers, neg_accuracies, linestyle = '--', label='Negative Accuracy')
        ax.plot(layers, accuracies,  label=' Accuracy')
        # Add a horizontal line at y=0.5 for random accuracy
        ax.axhline(y=0.5, color='r', linestyle='--', label='Random Accuracy (0.5)')
        ax.set_title('Filter-CAV Internal Coherence')
        ax.set_xlabel('Layers')
        #rotate x-axis labels for better readability
        ax.set_xticklabels(layers, rotation=90, ha='right')
        ax.set_ylabel('Accuracy')
        ax.legend()

        # Turn on a simple dashed grid
        
        savepath = os.path.join(self.args.save_dir, f"cav_evaluation_{self.concept_type}.png")
        fig.savefig(savepath, bbox_inches='tight')
        print(f"Plot saved to {savepath}")

class LCR_Manager():
    CONCEPTS = ["HE", "MA", "SE", "EX", "IRMA", "NE"]
    def __init__(self, args=None):
        if not ("elements" in args.dataset_name.lower() or args.elements):
            if args.experiment_type == "multiclass":
                self.concept_loaders = {concept: Concept_Loader(concept, args) for concept in self.CONCEPTS}
            elif args.experiment_type == "binary":
                self.concept_loaders = {"MA": Concept_Loader("MA", args)}
        else:
            if args.experiment_type == "binary1concept":
                self.concept_loaders = {"square": Concept_Loader("square", args)}
            elif args.experiment_type == "binary2concept":
                self.concept_loaders = {"square": Concept_Loader("square", args), 
                                        "circle": Concept_Loader("circle", args)}
            elif args.experiment_type == "multiclass1concept":
                self.concept_loaders = {"square": Concept_Loader("square", args)}
            elif args.experiment_type == "multiclass3concept":
                self.concept_loaders = {"square": Concept_Loader("square", args), 
                                       "circle": Concept_Loader("circle", args), 
                                       "triangle": Concept_Loader("triangle", args)}
            else:
                raise NotImplementedError(f"Experiment type {args.experiment_type} not implemented for elements dataset")
        self.recompute_interval = args.recompute_interval
        self.recompute_counter = 0

    def compute_lcr(self, model, model_name):
        self.recompute_counter += 1
        if self.recompute_counter == 1 or (self.recompute_interval != -1 and self.recompute_counter % self.recompute_interval == 0):
            # print("Computing CAVs...")
            self.computed_cavs = True	
            return {concept: loader.compute_lcr(model, model_name) for concept, loader in self.concept_loaders.items()}
        else:
            # print("Using precomputed CAVs...")
            return {concept: loader.cavs_layerwise for concept, loader in self.concept_loaders.items()}