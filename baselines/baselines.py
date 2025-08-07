from lcr.lcr_creator import LCR_Manager
import torch.nn as nn
import torch

class PCBMWrapper(nn.Module):
    def __init__(self, model_wrapper, args):
        super().__init__()
        self.model = model_wrapper  # Can be ResNetWrapper, DenseNet121Wrapper, etc.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.args = args
        self.cav_manager = LCR_Manager(args=args)
        self.in_pcbm_mode = False
        self.eval_flag = False
        self.residual_head_created = False
        if args.experiment_type =="binary":
            n_concepts  = 1
        elif args.experiment_type == "multiclass":
            n_concepts = len(LCR_Manager.CONCEPTS)
        else:
            raise ValueError(f"Unsupported experiment type: {args.experiment_type}. Supported types are 'binary' and 'multiclass'.")
        self.prediction_head = torch.nn.Linear(n_concepts, args.num_classes, device=self.device)

    def create_residual_head(self, x):
        self.model.activations.clear()
        with torch.no_grad():
            _ = self.model(x)
        act = next(iter(self.model.activations.values())).detach()
        act = act.reshape(act.shape[0], -1)
        self.residual_head = torch.nn.Linear(act.shape[1], self.args.num_classes, device=self.device)
        self.residual_head_created = True
        self.use_residual_head = False

    def forward(self, x, return_acts=True):
        if not self.residual_head_created:
            self.create_residual_head(x)
        if self.in_pcbm_mode:
            return self.forward_cbm(x)
        return self.model(x, return_acts=return_acts)

    def change2pcbm(self):
        
        if hasattr(self, 'changed2pcbm'):
            raise Warning("Changing to PCBM mode multiple times is not recommended. This may lead to unexpected behavior.")
        else:
            self.changed2pcbm = True
        cavs = self.cav_manager.compute_cav(self.model, self.args.model_name) 
        # whatch out with this^ if changing to pcbm multiple times, not what it is intended for
        # if doing so, check what args.cavs_recompute is and adjust it accordingly
        cav_matrix = []
        for concept in cavs:
            cav_vector, _ = next(iter(cavs[concept].values())) #is dict with single entry, namely the target layer
            cav_tensor = torch.tensor(cav_vector, dtype=torch.float32).to(self.device)
            cav_matrix.append(cav_tensor)
        self.cav_matrix = torch.stack(cav_matrix).to(self.device)
        self.in_pcbm_mode = True
        self.use_residual_head = False

    def change2pcbmh(self):
        if hasattr(self, 'changed2pcbmh'):
            raise Warning("Changing to PCBMH mode multiple times is not recommended. This may lead to unexpected behavior.")
        elif not hasattr(self, 'changed2pcbm'):
            raise Warning("You must first change to PCBM mode before changing to PCBMH mode. This may lead to unexpected behavior.")
        else:
            self.changed2pcbmh = True

        if not self.in_pcbm_mode:
            self.change2pcbm()
        self.use_residual_head = True

    def _change2normal(self):
        self.in_pcbm_mode = False

    def forward_cbm(self, x):
        self.model.activations.clear()
        with torch.no_grad():
            _ = self.model(x)
        act = next(iter(self.model.activations.values())).detach()
        act = act.reshape(act.shape[0], -1)
        projections = act @ self.cav_matrix.T
        logits = self.prediction_head(projections)
        if self.use_residual_head:
            logits += self.residual_head(act)
        return logits if self.eval_flag else (logits, projections)

    def eval(self):
        super().eval()
        self.eval_flag = True

    def train(self, mode=True):
        super().train(mode)
        self.eval_flag = not mode


class LinearProbeWrapper(nn.Module):
    def __init__(self, model_wrapper: nn.Module, num_classes: int):
        """
        Args:
            model_wrapper (nn.Module): A wrapper like ResNetWrapper with `.activations`.
            num_classes (int): Number of classes for each linear probe.
        """
        super().__init__()
        self.model = model_wrapper
        self.num_classes = num_classes
        self.probe_heads = {}  # key: probe_id, value: nn.Linear

    def forward(self, x, return_acts=False):
        return self.model(x, return_acts=return_acts)

    def forward_aux(self, x, concept_id: str):
        """
        Forward pass through the probe head associated with the given probe_id.
        Initializes the probe head on first call for that ID.
        """
        self.model.activations.clear()
        _ = self.model(x)  # gradients enabled

        act = next(iter(self.model.activations.values()))
        act = act.reshape(act.shape[0], -1)

        if concept_id not in self.probe_heads:
            input_dim = act.shape[1]
            self.probe_heads[concept_id] = nn.Linear(input_dim, self.num_classes, device=act.device)

        logits = self.probe_heads[concept_id](act)
        return logits


class FeatureExtractorBuilder:
    @staticmethod
    def build(model: nn.Module, model_name: str) -> nn.Module:
        """
        Returns a feature extractor module that outputs the features right before the classifier.
        The returned module can be used as a frozen backbone or as input to auxiliary heads.
        """
        model_name = model_name.lower()

        if "resnet" in model_name:
            return nn.Sequential(
                model.conv1,
                model.bn1,
                model.relu,
                model.maxpool,
                model.layer1,
                model.layer2,
                model.layer3,
                model.layer4,
                model.avgpool,
                nn.Flatten(1)
            )

        elif model_name == "densenet121":
            return nn.Sequential(
                model.features,
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(1)
            )

        elif model_name == "inceptionv3":
            # Inception is not sequentially defined, so we write the forward pass manually
            class InceptionFeatures(nn.Module):
                def __init__(self, inception):
                    super().__init__()
                    self.m = inception

                def forward(self, x):
                    x = self.m.Conv2d_1a_3x3(x)
                    x = self.m.Conv2d_2a_3x3(x)
                    x = self.m.Conv2d_2b_3x3(x)
                    x = self.m.maxpool1(x)
                    x = self.m.Conv2d_3b_1x1(x)
                    x = self.m.Conv2d_4a_3x3(x)
                    x = self.m.maxpool2(x)
                    x = self.m.Mixed_5b(x)
                    x = self.m.Mixed_5c(x)
                    x = self.m.Mixed_5d(x)
                    x = self.m.Mixed_6a(x)
                    x = self.m.Mixed_6b(x)
                    x = self.m.Mixed_6c(x)
                    x = self.m.Mixed_6d(x)
                    x = self.m.Mixed_6e(x)
                    x = self.m.Mixed_7a(x)
                    x = self.m.Mixed_7b(x)
                    x = self.m.Mixed_7c(x)
                    x = self.m.avgpool(x)
                    x = torch.flatten(x, 1)
                    return x

            return InceptionFeatures(model)

        else:
            raise ValueError(f"Unsupported model: {model_name}")

class AuxHeadWrapper(nn.Module):
    def __init__(self, model: nn.Module, args, aux_output_dim: int):
        """
        Wraps a model and adds an auxiliary head for multi-task learning.

        Args:
            model: A model with a final linear classifier (e.g., model.fc or model.classifier).
            args: Object with model_name (e.g., 'resnet50', 'densenet121', etc.).
            aux_output_dim: Number of output classes for the auxiliary task.
        """
        super().__init__()
        self.model = model
        self.args = args
        self.aux_output_dim = aux_output_dim

        # Build feature extractor
        self.feature_extractor = FeatureExtractorBuilder.build(model, args.model_name)

        # Will be created on first forward pass
        self.aux_head_created = False

    def forward(self, x, **kwargs):
        """
        Returns logits from the original model's classifier.
        """
        features = self.feature_extractor(x)

        if "resnet" in self.args.model_name or self.args.model_name == "inceptionv3":
            return self.model.fc(features)
        elif self.args.model_name == "densenet121":
            return self.model.classifier(features)
        else:
            raise ValueError(f"Unsupported model: {self.args.model_name}")

    def forward_aux(self, x, concept_id: str):
        """
        Returns logits from the auxiliary head associated with aux_id.
        Initializes the head on first call for that ID.
        """
        if not hasattr(self, "aux_heads"):
            self.aux_heads = {}

        features = self.feature_extractor(x)

        if concept_id not in self.aux_heads:
            self.aux_heads[concept_id] = nn.Linear(features.shape[1], self.aux_output_dim, device=features.device)

        return self.aux_heads[concept_id](features)