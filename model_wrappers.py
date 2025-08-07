from torchvision.models.resnet import BasicBlock, Bottleneck
from utils.model_layers import ALL_RESNET18_LAYERS, ALL_RESNET50_LAYERS, ALL_RESNET152_LAYERS, ALL_DENSENET121_LAYERS, ALL_INCEPTIONV3_LAYERS

GOOD_EX_HE_SE_LAYERS = ["layer4.0.downsample.0"]
GOOD_IRMA_LAYERS =  ["layer3.2.bn3"]
CURRENT_RN50_LAYERS = ["layer3.5.conv3", "layer4.2.conv3"]
USE_ALL_OVERWRITE = False

import torch.nn as nn

class ResNetWrapper(nn.Module):
    #def __init__(self, model, target_layers = ["layer3.5.conv3", "layer4.2.conv3"]):
    def __init__(self, model, target_layers=None):
        """
        Wrapper for ResNet (ResNet50, ResNet101, ResNet152) to extract activations from specific layers.

        Args:
            model (nn.Module): A ResNet model (e.g., resnet50, resnet152).
            target_layers (list): A list of layer names (e.g., ["layer1.1.conv2", "layer3.10.bn3"]).
        """
        super().__init__()
        self.model = model
        if target_layers is None:
            target_layers = GOOD_EX_HE_SE_LAYERS
            # target_layers = ["layer1.0.downsample.0"] #decent for rn152
            # target_layers = ALL_RESNET50_LAYERS
            # target_layers = ["layer3.13.bn1", "layer3.10.bn3", "layer3.8"]  
            
        else:
            target_layers = target_layers if isinstance(target_layers, list) else [target_layers]
        if USE_ALL_OVERWRITE:
            target_layers = self._set_to_all_layers(model)
        print(f"target layers: {target_layers}")
        self.target_layers = target_layers
        self.activations = {}

        # Register hooks for each target layer
        self.hook_handles = []
        for layer_name in target_layers:
            layer = self.get_layer_by_name(layer_name)
            if layer is not None:
                handle = layer.register_forward_hook(self.create_hook(layer_name))
                self.hook_handles.append(handle)
            else:
                print(f"printing all layers in model: {model}")
                for name, module in model.named_modules():
                    print(f"Layer: {name}, Module: {module}")
                raise ValueError(f"Layer '{layer_name}' not found in model.")

    def get_layer_by_name(self, layer_name):
        """
        Retrieves a layer inside the ResNet model using its name.
        Example: "layer1.1.conv2" or "layer3.10.bn3".
        Works across ResNet50, ResNet101, ResNet152.
        """
        parts = layer_name.split(".")
        module = self.model
        for part in parts:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part, None)
            if module is None:
                return None
        return module

    def create_hook(self, layer_name):
        """Creates a forward hook to store activations."""
        def hook(module, input, output):
            self.activations[layer_name] = output
        return hook

    def forward(self, x, return_acts=True):
        if not return_acts:
            # Forward pass through the model to get activations
            out = self.model(x)
            return out
        else:
            self.activations.clear()
            out = self.model(x)
            return out, self.activations

    def remove_hooks(self):
        """Removes all registered hooks to avoid memory leaks."""
        for handle in self.hook_handles:
            handle.remove()

    

    def _is_resnet18(self, model):
        # ResNet-18: BasicBlock, layers = [2,2,2,2]
        return (
            isinstance(model.layer1[0], BasicBlock) and
            [len(model.layer1), len(model.layer2), len(model.layer3), len(model.layer4)]
            == [2, 2, 2, 2]
        )

    def _is_resnet50(self, model):
        # ResNet-50: Bottleneck, layers = [3,4,6,3]
        return (
            isinstance(model.layer1[0], Bottleneck) and
            [len(model.layer1), len(model.layer2), len(model.layer3), len(model.layer4)]
            == [3, 4, 6, 3]
        )

    def _is_resnet152(self, model):
        # ResNet-152: Bottleneck, layers = [3,8,36,3]
        return (
            isinstance(model.layer1[0], Bottleneck) and
            [len(model.layer1), len(model.layer2), len(model.layer3), len(model.layer4)]
            == [3, 8, 36, 3]
        )

    def _set_to_all_layers(self, model):
        if self._is_resnet18(model):
            target_layers = ALL_RESNET18_LAYERS
        elif self._is_resnet50(model):
            target_layers = ALL_RESNET50_LAYERS
        elif self._is_resnet152(model):
            target_layers = ALL_RESNET152_LAYERS
        else:
            raise ValueError(f"Unrecognized ResNet variant: {model}")
        return target_layers



class InceptionV3Wrapper(nn.Module):
    def __init__(self, model, target_layers, use_aux_logits=True):
        """
        Wrapper for InceptionV3 to extract activations from specific layers.

        Args:
            model (nn.Module): A pretrained InceptionV3 model.
            target_layers (list): A list of layer names (e.g., ["Conv2d_4a_3x3", "Mixed_6e"]).
            use_aux_logits (bool): Whether to use auxiliary logits during training.
        """
        super().__init__()
        self.model = model
        if target_layers is None:
            target_layers = ["Mixed_7a.branch3x3_1.bn"]
        else:
            target_layers = target_layers if isinstance(target_layers, list) else [target_layers]
        if USE_ALL_OVERWRITE:
            target_layers = ALL_INCEPTIONV3_LAYERS
        self.target_layers = target_layers
        self.use_aux_logits = use_aux_logits
        self.activations = {}

        # Register hooks for each target layer
        self.hook_handles = []
        for layer_name in target_layers:
            layer = self.get_layer_by_name(layer_name)
            if layer is not None:
                handle = layer.register_forward_hook(self.create_hook(layer_name))
                self.hook_handles.append(handle)
            else:
                print(f"layers not found in model")

                raise ValueError(f"Layer '{layer_name}' not found in model.")


    def get_layer_by_name(self, layer_name):
        """
        Retrieves a layer inside the ResNet model using its name.
        Example: "Conv2d_4a_3x3", "Mixed_6e".
        Works across InceptionV3.
        """
        parts = layer_name.split(".")
        module = self.model
        for part in parts:
            new_module = getattr(module, part, None)
            
            if new_module is None:
                print(f"Layer '{layer_name}' not found in model.")
                print(f"got to part: {part} and module: {module}")
                print(f"available parts in module: {[name for name, _ in module.named_children()]}")
                return None
            module = new_module
        return module

    def create_hook(self, layer_name):
        """Creates a forward hook to store activations."""
        def hook(module, input, output):
            self.activations[layer_name] = output
        return hook

    def forward(self, x, return_acts=True):
        """Forward pass with activation extraction."""
        self.activations.clear()  # Reset activations before each forward pass
        output = self.model(x)

        if self.use_aux_logits and isinstance(output, tuple):
            output, aux_output = output
        else:
            aux_output = None
            
        if return_acts:
            return output, aux_output, self.activations
        else:
            return output, aux_output

    def remove_hooks(self):
        """Removes all registered hooks to avoid memory leaks."""
        for handle in self.hook_handles:
            handle.remove()


class DenseNet121Wrapper(nn.Module):
    def __init__(self, model, target_layers):
        """
        Wrapper for DenseNet121 to extract activations from specific layers.

        Args:
            model (nn.Module): A DenseNet121 model.
            target_layers (list): A list of layer names (e.g., ["denseblock1.denselayer4.conv2", "transition2.conv"]).
        """
        super().__init__()
        self.model = model
        if target_layers is None:
            target_layers = ["denseblock4.denselayer5.conv1"]  
        else:
            target_layers = target_layers if isinstance(target_layers, list) else [target_layers]
        if USE_ALL_OVERWRITE:
            target_layers = ALL_DENSENET121_LAYERS
        self.target_layers = target_layers
        self.activations = {}

        # Register hooks for each target layer
        self.hook_handles = []
        for layer_name in target_layers:
            layer = self.get_layer_by_name(layer_name)
            if layer is not None:
                handle = layer.register_forward_hook(self.create_hook(layer_name))
                self.hook_handles.append(handle)
            else:
                raise ValueError(f"Layer '{layer_name}' not found in model.")

    def get_layer_by_name(self, layer_name):
        """
        Retrieves a layer inside the DenseNet model using its name.
        Example: "denseblock1.denselayer4.conv2", "transition2.conv".
        """
        parts = layer_name.split(".")
        module = self.model.features  # DenseNet stores all layers in 'features'
        for part in parts:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part, None)
            if module is None:
                return None
        return module

    def create_hook(self, layer_name):
        """Creates a forward hook to store activations (without detaching)."""
        def hook(module, input, output):
            self.activations[layer_name] = output  # Keep output for backprop
        return hook

    def forward(self, x, return_acts=True):
        """Forward pass with activation extraction."""
        self.activations.clear()  # Reset activations before each forward pass
        output = self.model(x)  # DenseNet does not have auxiliary classifiers
        if return_acts:
            return output, self.activations
        else:
            return output

   
def wrap_model(args, model, layers):
    """Wrap the model with a custom wrapper."""
    if "resnet" in args.model_name:
        return ResNetWrapper(model, target_layers=layers)
    elif args.model_name == "densenet121":
        return DenseNet121Wrapper(model, target_layers=layers)
    elif args.model_name == "inceptionv3":
        return InceptionV3Wrapper(model, target_layers=layers)
    else:
        raise ValueError(f"Unsupported model name: {args.model_name}")
    
if __name__ == "__main__":
    import torchvision.models as models
    # 1) ResNet‐152
    
        # # 2) DenseNet-121
    densenet121 = models.densenet121(pretrained=False)
    print("\n=== DenseNet-121 ===")
    print(densenet121)

    # 3) Inception-V3
  
    def get_model_layers_list(model):
        """
        Returns a list of every named sub-module of `model`,
        e.g. ['conv1', 'bn1', 'layer1.0.conv1', …]
        """
        return [name for name, _ in model.named_modules() if name]

    def print_layers_as_list(model, var_name="layers"):
        """
        Prints the list of layer names as a Python literal, e.g.:

        layers = [
            'conv1',
            'bn1',
            'layer1.0.conv1',
            …
        ]
        """
        layers = get_model_layers_list(model)
        entries = ",\n    ".join(f"'{n}'" for n in layers)
        print(f"{var_name} = [\n    {entries}\n]")


