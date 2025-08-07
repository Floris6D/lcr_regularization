import torchvision.models as models

class ModelInfo:
    def __init__(self, model_name, model, input_size, weights):
        self.model_name = model_name
        self.model = model
        self.input_size = input_size
        self.weights = weights

# Ensure name of key in dictioanry and the one passed to 
# modelinfo are the same
MODEL_DICT = {
        "resnet50":     ModelInfo("resnet50", 
                                models.resnet50, 
                                224,
                                models.ResNet50_Weights),
        "resnet152":    ModelInfo("resnet152", 
                                models.resnet152, 
                                224,
                                models.ResNet152_Weights),
        "densenet121":  ModelInfo("densenet121",
                                models.densenet121,
                                224, 
                                models.DenseNet121_Weights),
        "inceptionv3":  ModelInfo("inceptionv3", 
                                models.inception_v3,
                                299,
                                models.Inception_V3_Weights),
        "resnet18":    ModelInfo("resnet18",
                                models.resnet18, 
                                224,
                                models.ResNet18_Weights),
    }

DIRNAME_DATA_STATS = "eyepacs_data_stats"