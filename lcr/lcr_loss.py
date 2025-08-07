import torch
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


class BaseLoss(nn.Module):
    def __init__(self):
        """
        """
        super().__init__()

    def calc_loss(self, activations, cavs):
        raise NotImplementedError("Subclasses should implement this method.")
    
    def next_epoch(self):
        """
        Placeholder for any operations needed at the start of a new epoch.
        """
        pass
    
    def plot_distances(self):
        """
        Placeholder for any plotting operations needed.
        """
        pass

class FilterCavDistanceLoss(BaseLoss):
    def __init__(self, save_flag = False, plot_dir = None, margin = 0.1):
        super().__init__()
        self.epoch = 1
        self.activations = {1:[]}
        self.save_flag = save_flag
        self.plot_dir = plot_dir
        self.margin = margin

    def next_epoch(self):
        self.epoch += 1
        self.activations[self.epoch] = []

    def calc_loss(self, activations, cavs):
        """
        Computes a loss that penalizes activations that are close to the CAV decision boundary.
        
        activations: dict, {layer_name: torch.Tensor(batch_size, ...)}
        cavs: dict, {layer_name: (np.ndarray, float)} where each value is a tuple (CAV vector, bias)
        
        Returns:
        loss: A scalar tensor representing the total loss.
        """
        layers_activations = activations.keys()
        layers_cavs = next(iter(cavs.values())).keys()
        if layers_activations != layers_cavs:
            print("Layers of activations and CAVs do not match")
            print(f"Activations: {layers_activations}")
            print(f"CAVs: {layers_cavs}")
            raise ValueError
        loss = 0.0
        for concept in cavs:
            for layer in layers_activations:
                # Flatten activations
                layer_acts = activations[layer].reshape(activations[layer].shape[0], -1)  # (batch_size, num_features)
                
                # Convert CAV and bias to tensor
                cav_vector, bias = cavs[concept][layer]
                cav_tensor = torch.tensor(cav_vector, dtype=layer_acts.dtype, device=layer_acts.device)  # (num_features,)
                bias_tensor = torch.tensor(bias, dtype=layer_acts.dtype, device=layer_acts.device)  # Scalar
                
                # Compute signed distance to decision boundary
                dist = layer_acts @ cav_tensor + bias_tensor
                if self.save_flag:
                    _dist = list(dist.cpu().detach().numpy())
                    self.activations[self.epoch].extend(_dist)
                distances = torch.abs(dist)
                
                # Penalize points close to the decision boundary  
                penalty = torch.exp(-distances / self.margin)
                loss += torch.mean(penalty)  
        return loss
            

    def plot_distances(self):
        if not self.save_flag or self.plot_dir is None:
            return
        
        os.makedirs(self.plot_dir, exist_ok=True)
        
        for epoch, distances in self.activations.items():
            plt.figure()
            plt.hist(distances, bins=50, alpha=0.75)
            plt.title(f'Epoch {epoch} Distances')
            plt.xlabel('Distance')
            plt.ylabel('Frequency')
            
            plot_path = os.path.join(self.plot_dir, f'distances_epoch_{epoch}.png')
            plt.savefig(plot_path)
            plt.close()


class SubspaceNormLoss(BaseLoss):
    def __init__(self, norm_order=2, save_flag=False, plot_dir=None, margin=0.1):
        super().__init__()
        self.norm_order = norm_order
        self.epoch = 1
        self.activations = {1: []}
        self.save_flag = save_flag
        self.plot_dir = plot_dir
        self.margin = margin

    def next_epoch(self):
        self.epoch += 1
        self.activations[self.epoch] = []

    def calc_loss(self, activations, cavs):
        layers_activations = activations.keys()
        layers_cavs = next(iter(cavs.values())).keys()
        if layers_activations != layers_cavs:
            raise ValueError("Layers of activations and CAVs do not match")

        loss = 0.0
        for layer in layers_activations:
            layer_acts = activations[layer].reshape(activations[layer].shape[0], -1)  # (B, D)

            cav_matrix = torch.stack([
                torch.tensor(cavs[concept][layer][0], dtype=layer_acts.dtype, device=layer_acts.device)
                for concept in cavs
            ], dim=1)  # Shape: (D, K)

            proj = layer_acts @ cav_matrix @ torch.linalg.pinv(cav_matrix.T @ cav_matrix) @ cav_matrix.T  # (B, D)

            residuals = layer_acts - proj
            distances = torch.norm(residuals, p=self.norm_order, dim=1)  # (B,)

            if self.save_flag:
                self.activations[self.epoch].extend(distances.detach().cpu().numpy())
            loss += torch.mean(distances)
        return loss

    def plot_distances(self):
        if not self.save_flag or self.plot_dir is None:
            return
        
        os.makedirs(self.plot_dir, exist_ok=True)
        
        for epoch, distances in self.activations.items():
            plt.figure()
            plt.hist(distances, bins=50, alpha=0.75)
            plt.title(f'Epoch {epoch} Subspace Distances (L{self.norm_order})')
            plt.xlabel(f'Distance (L{self.norm_order})')
            plt.ylabel('Frequency')
            
            plot_path = os.path.join(self.plot_dir, f'subspace_distances_epoch_{epoch}.png')
            plt.savefig(plot_path)
            plt.close()

class SubspaceCosineLoss(BaseLoss):
    def __init__(self, save_flag=False, plot_dir=None):
        super().__init__()
        self.epoch = 1
        self.activations = {1: []}
        self.save_flag = save_flag
        self.plot_dir = plot_dir

    def next_epoch(self):
        self.epoch += 1
        self.activations[self.epoch] = []

    def calc_loss(self, activations, cavs, **kwargs):
        """
        Computes a loss based on cosine distance to the subspace spanned by all CAV vectors.
        """
        def get_cav_vector(cav): # For compatililty if decisoun boundary is passed as well 
            if isinstance(cav, (tuple, list)):
                return cav[0]
            return cav
        layers_activations = activations.keys()
        layers_cavs = next(iter(cavs.values())).keys()
        if layers_activations != layers_cavs:
            raise ValueError("Layers of activations and CAVs do not match")

        loss = 0.0
        for layer in layers_activations:
            layer_acts = activations[layer].reshape(activations[layer].shape[0], -1)  # (B, D)

            cav_matrix = torch.stack([
                torch.tensor(get_cav_vector(cavs[concept][layer]), dtype=layer_acts.dtype, device=layer_acts.device)
                for concept in cavs
            ], dim=0)  # (D, K)
            cav_matrix = cav_matrix.T

            # Project activations onto subspace
            cav_cov = cav_matrix.T @ cav_matrix  # (K, K)
            cav_cov_inv = torch.linalg.pinv(cav_cov)  # (K, K)
            proj = layer_acts @ cav_matrix @ cav_cov_inv @ cav_matrix.T  # (B, D)
            
            num = torch.sum(layer_acts * proj, dim=1)
            den = (layer_acts.norm(p=2, dim=1) * proj.norm(p=2, dim=1) + 1e-8).detach()
            cos_sim = num / den
            cos_dist = 1.0 - cos_sim
            # get dimensionality of the CAVs
            dimensionality = cav_matrix.shape[0]
            cos_dist*=dimensionality**0.5 

            if self.save_flag:
                self.activations[self.epoch].extend(cos_dist.detach().cpu().numpy())

            # Penalize points far from the subspace
            loss += torch.mean(cos_dist)
        return loss

    def plot_distances(self):
        if not self.save_flag or self.plot_dir is None:
            return
        os.makedirs(self.plot_dir, exist_ok=True)
        for epoch, distances in self.activations.items():
            plt.figure()
            plt.hist(distances, bins=50, alpha=0.75)
            plt.title(f'Epoch {epoch} Subspace Cosine Distances')
            plt.xlabel('Cosine Distance (1 - cos_sim)')
            plt.ylabel('Frequency')
            
            plot_path = os.path.join(self.plot_dir, f'subspace_cosine_distances_epoch_{epoch}.png')
            plt.savefig(plot_path)
            plt.close()

class DBDistanceLoss(BaseLoss):
    def __init__(self, margin=0.1, **kwargs):
        """
        margin: Controls how sharply points near the boundary are penalized
        """
        super().__init__()
        self.margin = margin

    def calc_loss(self, activations, svm_models):
        """
        acts: (batch_size, num_features) torch.Tensor
        svm_model: A trained sklearn.svm.SVC object (kernel: 'rbf', 'poly', or 'sigmoid')
        Returns: scalar loss
        """
        loss = []
        for layer, acts in activations.items():
            for concept in svm_models:
                svm_model = svm_models[concept][layer]
                # Extract SVM components
                support_vectors = torch.tensor(svm_model.support_vectors_, dtype=acts.dtype, device=acts.device)
                dual_coefs = torch.tensor(svm_model.dual_coef_, dtype=acts.dtype, device=acts.device).squeeze(0)
                intercept = torch.tensor(svm_model.intercept_, dtype=acts.dtype, device=acts.device).item()
                gamma = svm_model._gamma
                kernel = svm_model.kernel
                degree = svm_model.degree
                coef0 = svm_model.coef0

                acts = acts.reshape(acts.shape[0], -1)
                diff = acts.unsqueeze(1) - support_vectors.unsqueeze(0)  # (batch_size, n_support, num_features)
                sq_dists = torch.sum(diff ** 2, dim=2)  # (batch_size, n_support)

                if kernel == 'rbf':
                    kernels = torch.exp(-gamma * sq_dists)
                elif kernel == 'poly':
                    dot_products = (acts @ support_vectors.T)  # (batch_size, n_support)
                    kernels = (gamma * dot_products + coef0) ** degree
                elif kernel == 'sigmoid':
                    dot_products = (acts @ support_vectors.T)  # (batch_size, n_support)
                    kernels = torch.tanh(gamma * dot_products + coef0)
                else:
                    raise NotImplementedError(f"Kernel '{kernel}' not supported in loss function")

                decision_scores = kernels @ dual_coefs + intercept  # (batch_size,)

                distances = torch.abs(decision_scores)
                if self.margin != 0:
                    penalty = torch.exp(-distances / self.margin)
                else: # No margin, just use the distance, used for CAR with rbf kernel
                    penalty = -distances
                loss.append(penalty)
        loss = torch.stack(loss, dim=0)  # (num_layers, batch_size)
        return torch.mean(loss)

    