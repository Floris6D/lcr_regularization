from utils.global_vars import MODEL_DICT
import torch.nn as nn
from torchvision import models
# from torchvision.models.densenet import ResNet50_Weights, ResNet152_Weights, DenseNet121_Weights, InceptionV3_Weights


def load_pretrained_model(model_name, num_classes, use_pretrained=True):
    """Load a specified pretrained model and adapt it for medical data."""
    model_name = model_name.lower()
    
    
    if model_name not in MODEL_DICT:
        raise ValueError(f"Unsupported model name: {model_name}. Choose from {list(MODEL_DICT.keys())}")
    weights = MODEL_DICT[model_name].weights.DEFAULT if use_pretrained else None
    model = MODEL_DICT[model_name].model(weights = weights)
    # Modify the final layer for medical classification
    if "resnet" in model_name or "inceptionv3" in model_name:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif "densenet121" in model_name:
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    else: 
        raise ValueError(f"Unsupported model name: <{model_name}> Choose from {list(MODEL_DICT.keys())}")
    
    return model

# Example usage
if __name__ == "__main__":
    model = load_pretrained_model("resnet18", num_classes=5)  # Example for 5-class classification
    print(model)
