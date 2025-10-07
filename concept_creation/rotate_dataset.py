import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm 

def rotate_eye_image(image: Image.Image):
    """Rotates an image so that the brightest spot near the center is pointing upwards."""
    img = np.array(image)
    if img.shape[-1] == 4:  # Handle potential alpha channel
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Apply Gaussian blur to smooth the image
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    # Find the brightest spot (optic disc) by looking for the max intensity
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(blurred)

    # Get the center of the image
    center_x, center_y = img.shape[1] // 2, img.shape[0] // 2

    # Compute the angle to rotate
    dx, dy = max_loc[0] - center_x, max_loc[1] - center_y
    angle = np.degrees(np.arctan2(dy, dx)) - 90  # Rotate so it's upwards

    # Get the rotation matrix
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)

    # Perform the rotation
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # Convert back to PIL Image
    return Image.fromarray(rotated), M  # Also return the rotation matrix

def rotate_annotations(annotation: Image.Image, M, img_size):
    """Rotates an annotation mask while preserving discrete class values (0-4) and color mapping."""
    annotation = np.array(annotation)

    # Check if the image is in 'P' mode (palette-based), then preserve it
    if annotation.ndim == 3:  # If it's RGB
        rotated_ann = cv2.warpAffine(annotation, M, img_size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        return Image.fromarray(rotated_ann.astype(np.uint8))
    
    elif annotation.ndim == 2:  # If it's single-channel (label mask)
        rotated_ann = cv2.warpAffine(annotation, M, img_size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        return Image.fromarray(rotated_ann.astype(np.uint8), mode="P")  # Keep palette mode

    else:
        raise ValueError("Unexpected annotation format")



def process_directories(images_dir, annotations_dirs, output_images_dir, output_annotations_dirs, concept_ids):
    """Processes all images and corresponding annotations, applies rotation, and saves them."""
    print(f"Processing images from {images_dir}")# and annotations from {annotations_dirs}")	
    print(f"Saving rotated images to {output_images_dir}")# and annotations to {output_annotations_dirs}")
    print(f"Concept IDs: {concept_ids}")
    cont_statement = input("Press OK to continue, any other key to exit: ")
    if cont_statement.lower() != "ok":
        print("Exiting...")
        return

    os.makedirs(output_images_dir, exist_ok=True)
    for id in concept_ids:
        os.makedirs(output_annotations_dirs[id], exist_ok=True)
    
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    skipping = True
    for i, image_file in tqdm(enumerate(image_files)):
        #check if the next file has started processing, then skip this one
        if i < (len(image_files)-1) and skipping:
            next_img = image_files[i+1]
            next_path = os.path.join(output_images_dir, next_img)
            if os.path.exists(next_path):
                print(f"--- skipping image{image_file} - already processed")
                continue
        else:
            skipping = False
        
        image_path = os.path.join(images_dir, image_file)
        image_save_path = os.path.join(output_images_dir, image_file)
        
        # Open images
        image = Image.open(image_path)
        annotations = {}
        for id in concept_ids:
            try:
                annotations[id] = Image.open(f"{annotations_dirs[id]}/{image_file}")
            except FileNotFoundError:
                continue
        # Rotate image and get transformation matrix
        rotated_image, M = rotate_eye_image(image)

        # Rotate annotation with the same transformation
        rotated_annotations = {id: rotate_annotations(annotations[id], M, (image.width, image.height)) for id in annotations.keys()}        
        # Save results
        rotated_image.save(image_save_path)
        # If using "P" mode:
        for id, rotated_annotation in rotated_annotations.items():
            save_path = os.path.join(output_annotations_dirs[id], image_file)
            rotated_annotation.save(save_path, format="PNG")


from config import PATH_IMG, PATHS_SEGMENTATION, PATH_IMG_ROTATED, PATHS_SEGMENTATION_ROTATED, CONCEPT_IDS
process_directories(PATH_IMG, PATHS_SEGMENTATION, PATH_IMG_ROTATED, PATHS_SEGMENTATION_ROTATED, CONCEPT_IDS)

