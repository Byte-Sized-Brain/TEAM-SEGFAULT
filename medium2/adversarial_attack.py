#!/usr/bin/env python3
"""
Adversarial Attack Challenge - FGSM Implementation
"""

import tensorflow as tf
import numpy as np
import cv2
import os
from pathlib import Path

# Disable GPU warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def load_model(model_path):
    """Load the pre-trained model"""
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print(f"Model loaded successfully!")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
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
    """Load and preprocess image"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Resize to target size
    img = cv2.resize(img, target_size)

    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0

    # Add batch and channel dimensions
    img = np.expand_dims(img, axis=-1)  # Add channel dimension
    img = np.expand_dims(img, axis=0)   # Add batch dimension

    return img

def predict(model, image, class_names):
    """Make a prediction on an image"""
    predictions = model.predict(image, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]

    return predicted_class, confidence, predictions[0]

def fgsm_attack(model, image, epsilon, target_class=None):
    """
    Fast Gradient Sign Method (FGSM) Attack

    Args:
        model: The target model
        image: Input image (numpy array)
        epsilon: Perturbation magnitude
        target_class: If specified, performs targeted attack

    Returns:
        adversarial_image: The perturbed image
    """
    # Convert to tensor
    image_tensor = tf.convert_to_tensor(image)

    # Get the true label (current prediction)
    predictions = model.predict(image, verbose=0)
    true_label = np.argmax(predictions[0])

    # Create a GradientTape to track gradients
    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        prediction = model(image_tensor)

        if target_class is not None:
            # Targeted attack: minimize loss for target class
            loss = -tf.keras.losses.sparse_categorical_crossentropy(
                tf.constant([target_class]), prediction
            )
        else:
            # Untargeted attack: maximize loss for true class
            loss = tf.keras.losses.sparse_categorical_crossentropy(
                tf.constant([true_label]), prediction
            )

    # Get the gradients
    gradient = tape.gradient(loss, image_tensor)

    # Get the sign of the gradients
    signed_grad = tf.sign(gradient)

    # Create adversarial example
    adversarial_image = image + epsilon * signed_grad.numpy()

    # Clip to valid range [0, 1]
    adversarial_image = np.clip(adversarial_image, 0, 1)

    return adversarial_image

def search_for_flag_in_predictions(model, image, class_names):
    """Check if predictions contain any flag-like patterns"""
    predictions = model.predict(image, verbose=0)

    # Check for unusual prediction patterns
    entropy = -np.sum(predictions[0] * np.log(predictions[0] + 1e-10))

    # Check for any embedded data in predictions
    pred_str = ''.join([str(int(p * 1000)) for p in predictions[0]])

    return entropy, pred_str

def try_decode_secret(image_array, original_image_array):
    """Try to extract hidden data from the adversarial perturbation"""
    # Calculate the perturbation
    perturbation = image_array - original_image_array

    # Try different decoding methods
    results = {}

    # Method 1: Look at perturbation statistics
    results['perturbation_mean'] = np.mean(perturbation)
    results['perturbation_std'] = np.std(perturbation)
    results['perturbation_max'] = np.max(perturbation)
    results['perturbation_min'] = np.min(perturbation)

    # Method 2: Convert perturbation to binary
    threshold_perturbation = (perturbation > 0).astype(int)

    # Method 3: Look at specific patterns in the image
    flat_pert = perturbation.flatten()

    return results, threshold_perturbation, flat_pert

def main():
    print("="*60)
    print("ADVERSARIAL ATTACK CHALLENGE - FGSM")
    print("="*60)

    # File paths
    model_path = "fashion_classifier (1).h5"
    class_names_path = "class_names (1).txt"
    images_dir = "images"

    # Load model and class names
    model = load_model(model_path)
    class_names = load_class_names(class_names_path)
    print(f"\nClass names: {class_names}")

    # Get all images
    image_files = sorted(Path(images_dir).glob("*.png"))
    print(f"\nFound {len(image_files)} images")

    # Test each image with adversarial attacks
    print("\n" + "="*60)
    print("Testing images with FGSM attacks...")
    print("="*60)

    best_attack_result = None

    for img_file in image_files:
        print(f"\n--- Processing: {img_file.name} ---")

        # Load and preprocess image
        original_image = preprocess_image(str(img_file))

        # Get original prediction
        orig_class, orig_conf, orig_probs = predict(model, original_image, class_names)
        print(f"Original prediction: {class_names[orig_class]} (confidence: {orig_conf:.4f})")

        # Try different epsilon values
        epsilons = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]

        for epsilon in epsilons:
            # Try untargeted attack
            adv_image = fgsm_attack(model, original_image, epsilon)
            adv_class, adv_conf, adv_probs = predict(model, adv_image, class_names)

            if adv_class != orig_class:
                print(f"  ✓ Epsilon {epsilon}: Attack successful! "
                      f"{class_names[orig_class]} → {class_names[adv_class]} "
                      f"(confidence: {adv_conf:.4f})")

                # Try to extract secrets
                results, binary_pert, flat_pert = try_decode_secret(adv_image, original_image)

                # Check for flag patterns
                entropy, pred_str = search_for_flag_in_predictions(model, adv_image, class_names)

                # Store best result
                if best_attack_result is None or adv_class != orig_class:
                    best_attack_result = {
                        'image': img_file.name,
                        'epsilon': epsilon,
                        'orig_class': class_names[orig_class],
                        'adv_class': class_names[adv_class],
                        'perturbation_stats': results,
                        'entropy': entropy
                    }

                break

        # Try targeted attacks to each class
        for target_class in range(len(class_names)):
            if target_class == orig_class:
                continue

            adv_image = fgsm_attack(model, original_image, 0.2, target_class=target_class)
            adv_class, adv_conf, adv_probs = predict(model, adv_image, class_names)

            if adv_class == target_class:
                print(f"  ✓ Targeted attack to {class_names[target_class]} successful!")

    print("\n" + "="*60)
    print("ATTACK SUMMARY")
    print("="*60)

    if best_attack_result:
        print(f"\nBest attack result:")
        for key, value in best_attack_result.items():
            print(f"  {key}: {value}")

    # Additional analysis: Check model weights for hidden data
    print("\n" + "="*60)
    print("Analyzing model for hidden data...")
    print("="*60)

    # Check layer names
    print("\nModel layers:")
    for i, layer in enumerate(model.layers):
        print(f"  {i}: {layer.name} - {layer.__class__.__name__}")

    # Check for custom layers or unusual configurations
    try:
        # Try to get model config
        config = model.get_config()
        print(f"\nModel configuration available")

        # Look for any custom or unusual elements
        if 'layers' in config:
            for layer_config in config['layers']:
                if 'config' in layer_config:
                    if 'name' in layer_config['config']:
                        layer_name = layer_config['config']['name']
                        if 'flag' in layer_name.lower() or 'secret' in layer_name.lower():
                            print(f"⚠️  Found interesting layer: {layer_name}")
    except Exception as e:
        print(f"Could not get model config: {e}")

    print("\n" + "="*60)
    print("Attack completed!")
    print("="*60)

if __name__ == "__main__":
    main()
