import torch
import matplotlib.pyplot as plt
import os

from model_loader import load_pretrained_model
from captum.attr import LayerGradCam, LayerAttribution



def generate_saliency_grad(model_path, dataloader, args, device):
    model = load_pretrained_model(args.model_name, dataloader.dataset.num_classes, use_pretrained=False)
    nested_state_dict = torch.load(model_path, weights_only=False)
    state_dict = {k.replace("model.", ""): v for k, v in nested_state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)   

    os.makedirs(args.save_dir, exist_ok=True)


    target_layer = model.layer4[-1] 
    gradcam = LayerGradCam(model, target_layer)

    for idx, (inputs, labels) in enumerate(dataloader):
        inputs = inputs.to(device)
        labels = labels.to(device)

        inputs.requires_grad_()
        model.zero_grad()

        # Get Grad-CAM attribution
        attr = gradcam.attribute(inputs, target=labels.item())  # batch size 1
        upsampled_attr = LayerAttribution.interpolate(attr, inputs.shape[2:])

        saliency = upsampled_attr.squeeze().cpu().detach()
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        saliency_np = saliency.numpy()

        # Original image
        img = inputs.detach().cpu().squeeze()
        if img.ndim == 3:
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            img = img.permute(1, 2, 0).numpy()

        # Overlay
        plt.figure(figsize=(6, 6))
        plt.imshow(img, cmap='gray')
        plt.imshow(saliency_np, cmap='inferno', alpha=0.5)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, f'gradcam_overlay_{idx}.png'), bbox_inches='tight', pad_inches=0)
        print(f"Saved Grad-CAM overlay for index {idx} to {args.save_dir}/gradcam_overlay_{idx}.png")
        plt.close()

        if idx >= 9:
            break
