import yaml
import os
from itertools import product
from typing import List, Dict, Optional

def generate_class_configs(colors: List[str],
                            shapes: List[str],
                            textures: List[str],
                            rules: Optional[List[Dict]] = None) -> List[Dict]:
    """
    Generate allowed (color, shape, texture) combinations based on given rules.

    Args:
        colors: list of all allowed colors
        shapes: list of all allowed shapes
        textures: list of all allowed textures
        rules: list of rules, each rule is a dict with keys:
            - 'type': 'always' | 'never'
            - 'attribute': 'color' | 'shape' | 'texture'
            - 'value': value to match (e.g., 'square')
            - 'target_attribute': attribute affected
            - 'target_value': value that must be (or must not be)

    Returns:
        List of dicts with 'color', 'shape', and 'texture' keys
    """

    # Generate full cartesian product
    combinations = list(product(colors, shapes, textures))

    def satisfies_rules(color, shape, texture):
        for rule in rules or []:
            source_val = {'color': color, 'shape': shape, 'texture': texture}[rule['attribute']]
            target_val = {'color': color, 'shape': shape, 'texture': texture}[rule['target_attribute']]
            if rule['type'] == 'always':
                if source_val == rule['value']:
                    if target_val != rule['target_value']:
                        return False
            elif rule['type'] == 'never':
                if source_val == rule['value']:
                    if target_val == rule['target_value']:
                        return False
        return True

    # Apply rules
    allowed_combinations = [
        {'color': c, 'shape': s, 'texture': t}
        for c, s, t in combinations
        if satisfies_rules(c, s, t)
    ]

    return allowed_combinations


# def save_full_dataset_yaml(class_configs, allowed_colors, allowed_shapes, allowed_textures, output_path):
#     """
#     Save the full dataset YAML file with allowed values, class configs, and dataset kwargs.
    
#     Args:
#         class_configs (list of dict): Generated valid combinations.
#         allowed_colors (list of str): List of allowed colors.
#         allowed_shapes (list of str): List of allowed shapes.
#         allowed_textures (list of str): List of allowed textures.
#         output_path (str): Path to save the YAML file.
#     """
#     full_yaml = {
#         'dataset': {
#             'params': {
#                 'allowed': {
#                     'colors': allowed_colors,
#                     'shapes': allowed_shapes,
#                     'textures': allowed_textures
#                 },
#                 'allowed_combinations': class_configs,
#                 'dataset_kwargs': {
#                     'element_n': 4,
#                     'element_seed': 456,
#                     'element_size': 64,
#                     'element_size_delta': 16,
#                     'img_size': 256,
#                     'loc_seed': 789,
#                     'n': 5000
#                 }
#             },
#             'target': 'elements.classes.ConceptElementDatasetCreator'
#         }
#     }
    
#     with open(output_path, 'w') as f:
#         yaml.dump(full_yaml, f, sort_keys=False)



def save_full_dataset_yaml(class_configs, allowed_colors, allowed_shapes, allowed_textures, output_path):
    """
    Save the full dataset YAML file with allowed values and allowed_combinations as lists (not dicts).
    
    Args:
        class_configs (list of dict): Generated valid combinations (color, shape, texture).
        allowed_colors (list of str): List of allowed colors.
        allowed_shapes (list of str): List of allowed shapes.
        allowed_textures (list of str): List of allowed textures.
        output_path (str): Path to save the YAML file.
    """

    cfgs = [
                    {'color': None, 'shape': 'square', 'texture': None},
                    {'color': None, 'shape': 'circle', 'texture': None},
                    {'color': None, 'shape': 'triangle', 'texture': None},
                    {'color': None, 'shape': 'plus', 'texture': None},
                    {'color': None, 'shape': 'cross', 'texture': None}
                ]
    #Filter configs out if shape not in allowed shapes
    cfgs = [config for config in cfgs if config['shape'] in allowed_shapes]
    # Transform each config dict into a list: [shape, color, texture]
    allowed_combinations = [
        [config['shape'], config['color'], config['texture']] 
        for config in class_configs
    ]
    
    full_yaml = {
        'dataset': {
            'params': {
                'allowed': {
                    'colors': allowed_colors,
                    'shapes': allowed_shapes,
                    'textures': allowed_textures
                },
                'allowed_combinations': allowed_combinations,
                'class_configs': cfgs,
                'dataset_kwargs': {
                    'element_n': 4,
                    'element_seed': 456,
                    'element_size': 64,
                    'element_size_delta': 16,
                    'img_size': 256,
                    'loc_seed': 789,
                    'n': 5000
                }
            },
            'target': 'elements.classes.ConceptElementDatasetCreator'
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(full_yaml, f, sort_keys=False, default_flow_style=False)


# Example Usage
if __name__ == "__main__":
    # Example
    colors = ['red', 'green', 'blue', 'yellow', 'cyan', 'magenta']
    shapes = ["square", 'plus', 'cross', "triangle"]
    textures = ['solid', 'spots_polka', 'stripes_diagonal', 'stripes_horizontal', 'stripes_vertical']  
    # colors = ['red', 'green', 'blue', 'yellow', 'cyan', 'magenta']
    # shapes = ['circle', 'triangle', 'plus', 'cross']
    # textures = ['solid', 'spots_polka', 'stripes_diagonal', 'stripes_horizontal', 'stripes_vertical']  
    rules = None
    # rules = [
    #     {'type': 'always', 
    #      'value': 'square', 
    #      'target_value': 'stripes_diagonal'},
    #     {'type': 'always',
    #      'value': "circle",
    #      'target_value': "stripes_diagonal"}
    # ]
  
    
        
    if not rules is None:
        for rule in rules:
            if rule["value"] in colors:
                rule["attribute"] = "color"
            elif rule["value"] in shapes:
                rule["attribute"] = "shape"
            elif rule["value"] in textures:
                rule["attribute"] = "texture"
            else:
                raise ValueError(f"Rule value {rule['value']} not in colors, shapes, or textures")
            if rule["target_value"] in colors:
                rule["target_attribute"] = "color"
            elif rule["target_value"] in shapes:
                rule["target_attribute"] = "shape"
            elif rule["target_value"] in textures:
                rule["target_attribute"] = "texture"
            else:
                raise ValueError(f"Rule target value {rule['target_value']} not in colors, shapes, or textures")
        print("Rules:")
        for rule in rules:
            print(f"{rule['value']} {rule['type']} {rule['target_value']}")
    else:
        print("No rules")
    configs = generate_class_configs(colors, shapes, textures, rules=rules)

    save_dir = "created_configs"
    save_name = "no_circles"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, f"{save_name}.yaml")
    save_full_dataset_yaml(class_configs=configs,
                            allowed_colors= colors,
                            allowed_shapes= shapes,
                            allowed_textures= textures,
                             output_path= save_path)