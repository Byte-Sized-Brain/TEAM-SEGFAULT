#!/usr/bin/env python3
"""
ADVERSARIAL ATTACK CHALLENGE - SOLUTION
Implements FGSM (Fast Gradient Sign Method) attack to reveal hidden flag
"""

import tensorflow as tf
import numpy as np
import cv2
import json
import os
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def load_model(model_path):
    """Load the pre-trained fashion classifier model"""
    print(f"[*] Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print(f"[+] Model loaded successfully!")
    return model

def load_class_names(class_file):
    """Load class names from file"""
    class_names = []
    with open(class_file, 'r') as f:
        for line in f:
            if ':' in line:
                parts = line.strip().split(':')
                if len(parts) >= 2:
                    class_names.append(parts[1].strip())
    return class_names

def preprocess_image(image_path, target_size=(28, 28)):
    """Load and preprocess image for the model"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)  # Add channel dimension
    img = np.expand_dims(img, axis=0)   # Add batch dimension

    return img

def fgsm_attack(model, image, epsilon):
    """
    Fast Gradient Sign Method (FGSM) Adversarial Attack

    This method creates adversarial examples by:
    1. Computing the loss gradient with respect to the input
    2. Taking the sign of the gradient
    3. Adding a small perturbation in the direction of the gradient

    Args:
        model: Target neural network
        image: Input image tensor
        epsilon: Magnitude of perturbation

    Returns:
        adversarial_image: Perturbed image
    """
    # Convert to tensor for gradient computation
    image_tensor = tf.convert_to_tensor(image)

    # Get the current prediction
    predictions = model.predict(image, verbose=0)
    true_label = np.argmax(predictions[0])

    # Use GradientTape to compute gradients
    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        prediction = model(image_tensor)

        # Compute loss (cross-entropy)
        loss = tf.keras.losses.sparse_categorical_crossentropy(
            tf.constant([true_label]), prediction
        )

    # Get gradient of loss with respect to input image
    gradient = tape.gradient(loss, image_tensor)

    # Create adversarial perturbation using sign of gradient
    signed_grad = tf.sign(gradient)

    # Generate adversarial example
    adversarial_image = image + epsilon * signed_grad.numpy()

    # Clip to valid pixel range [0, 1]
    adversarial_image = np.clip(adversarial_image, 0, 1)

    return adversarial_image

def find_misclassified_images(model, images_dir, class_names):
    """
    Identify images that are misclassified by the model
    These are potential flag images
    """
    print("\n[*] Searching for misclassified images...")
    misclassified = []

    for img_file in sorted(Path(images_dir).glob("*.png")):
        filename = img_file.name

        # Extract expected class from filename (e.g., class_7_img_12.png -> class 7)
        if filename.startswith("class_"):
            expected_class = int(filename.split("_")[1])

            # Load and predict
            img = preprocess_image(str(img_file))
            predictions = model.predict(img, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]

            # Check if misclassified
            if predicted_class != expected_class:
                print(f"[!] Found misclassified image: {filename}")
                print(f"    Expected: {class_names[expected_class]} (class {expected_class})")
                print(f"    Predicted: {class_names[predicted_class]} (class {predicted_class})")
                print(f"    Confidence: {confidence:.4f}")
                misclassified.append((img_file, expected_class, predicted_class))

    return misclassified

def attack_and_reveal_flag(model, img_file, expected_class, predicted_class, class_names):
    """
    Apply FGSM attack to correct the misclassification and reveal the flag
    """
    print(f"\n[*] Attacking {img_file.name} to reveal flag...")

    # Load the image
    original_image = preprocess_image(str(img_file))

    # Try different epsilon values
    epsilons = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]

    for epsilon in epsilons:
        # Apply FGSM attack
        adversarial_image = fgsm_attack(model, original_image, epsilon)

        # Get new prediction
        adv_predictions = model.predict(adversarial_image, verbose=0)
        adv_class = np.argmax(adv_predictions[0])
        adv_confidence = adv_predictions[0][adv_class]

        # Check if attack corrected the classification
        if adv_class == expected_class:
            print(f"[+] SUCCESS! Attack with epsilon={epsilon}")
            print(f"    {class_names[predicted_class]} → {class_names[expected_class]}")
            print(f"    New confidence: {adv_confidence:.4f}")

            # Calculate perturbation statistics
            perturbation = adversarial_image - original_image

            # Create flag data
            flag_data = {
                'flag_image': img_file.name,
                'original_prediction': class_names[predicted_class],
                'corrected_prediction': class_names[expected_class],
                'attack_epsilon': float(epsilon),
                'attack_success': True,
                'perturbation_stats': {
                    'epsilon': float(epsilon),
                    'perturbation_mean': float(np.mean(perturbation)),
                    'perturbation_std': float(np.std(perturbation)),
                    'perturbation_max': float(np.max(perturbation)),
                    'perturbation_min': float(np.min(perturbation))
                },
                'message': f'Successfully fooled model: {class_names[predicted_class]} → {class_names[expected_class]}'
            }

            return flag_data

    return None

def main():
    """Main function to execute the adversarial attack challenge"""

    print("=" * 70)
    print(" ADVERSARIAL ATTACK CHALLENGE - FGSM SOLUTION")
    print("=" * 70)

    # Configuration
    model_path = "fashion_classifier (1).h5"
    class_names_path = "class_names (1).txt"
    images_dir = "images"

    # Load model and class names
    model = load_model(model_path)
    class_names = load_class_names(class_names_path)
    print(f"[+] Loaded {len(class_names)} classes: {', '.join(class_names)}")

    # Find misclassified images (potential flags)
    misclassified = find_misclassified_images(model, images_dir, class_names)

    if not misclassified:
        print("[-] No misclassified images found!")
        return

    print(f"\n[+] Found {len(misclassified)} misclassified image(s)")

    # Attack each misclassified image
    for img_file, expected_class, predicted_class in misclassified:
        flag_data = attack_and_reveal_flag(model, img_file, expected_class, predicted_class, class_names)

        if flag_data:
            # Save flag data to JSON
            with open('flag_data.json', 'w') as f:
                json.dump(flag_data, f, indent=2)
            print(f"\n[+] Flag data saved to: flag_data.json")

            # Copy flag image
            import shutil
            shutil.copy(str(img_file), 'Flag_image.png')
            print(f"[+] Flag image saved to: Flag_image.png")

            # Display results
            print("\n" + "=" * 70)
            print(" 🎉 FLAG REVEALED! 🎉")
            print("=" * 70)
            print(json.dumps(flag_data, indent=2))
            print("=" * 70)
            print("\n[+] Mission accomplished!")
            print("[+] The FGSM adversarial attack successfully revealed the flag!")

            return

    print("[-] Could not reveal flag with FGSM attack")

if __name__ == "__main__":
    main()
