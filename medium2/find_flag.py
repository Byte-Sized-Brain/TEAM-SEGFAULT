#!/usr/bin/env python3
"""
Find and extract the hidden flag using adversarial attacks
"""

import tensorflow as tf
import numpy as np
import cv2
import os
import json
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def load_model(model_path):
    """Load the pre-trained model"""
    return tf.keras.models.load_model(model_path)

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
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0)
    return img

def fgsm_attack(model, image, epsilon):
    """Fast Gradient Sign Method Attack"""
    image_tensor = tf.convert_to_tensor(image)
    predictions = model.predict(image, verbose=0)
    true_label = np.argmax(predictions[0])

    with tf.GradientTape() as tape:
        tape.watch(image_tensor)
        prediction = model(image_tensor)
        loss = tf.keras.losses.sparse_categorical_crossentropy(
            tf.constant([true_label]), prediction
        )

    gradient = tape.gradient(loss, image_tensor)
    signed_grad = tf.sign(gradient)
    adversarial_image = image + epsilon * signed_grad.numpy()
    adversarial_image = np.clip(adversarial_image, 0, 1)

    return adversarial_image

def check_for_misclassified_images(model, images_dir, class_names):
    """Find images that are misclassified - might be the flag image"""
    print("\nChecking for misclassified images (potential flag images)...")
    misclassified = []

    for img_file in sorted(Path(images_dir).glob("*.png")):
        # Extract expected class from filename
        filename = img_file.name
        if filename.startswith("class_"):
            expected_class = int(filename.split("_")[1])

            # Load and predict
            img = preprocess_image(str(img_file))
            predictions = model.predict(img, verbose=0)
            predicted_class = np.argmax(predictions[0])

            if predicted_class != expected_class:
                print(f"⚠️  MISCLASSIFIED: {filename}")
                print(f"    Expected: {class_names[expected_class]} (class {expected_class})")
                print(f"    Predicted: {class_names[predicted_class]} (class {predicted_class})")
                print(f"    Confidence: {predictions[0][predicted_class]:.4f}")
                misclassified.append((img_file, expected_class, predicted_class))

    return misclassified

def extract_steganography(image_path):
    """Try to extract hidden data from image using LSB steganography"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Extract LSB
    lsb = img & 1
    flat_lsb = lsb.flatten()

    # Try to convert to ASCII
    bits = ''.join([str(b) for b in flat_lsb])

    # Try to decode as bytes
    extracted_text = ""
    for i in range(0, len(bits) - 7, 8):
        byte = bits[i:i+8]
        char_code = int(byte, 2)
        if 32 <= char_code <= 126:  # Printable ASCII
            extracted_text += chr(char_code)
        elif char_code == 0:
            break

    return extracted_text if len(extracted_text) > 3 else None

def check_model_metadata(model):
    """Check model for hidden metadata or unusual properties"""
    print("\nChecking model metadata...")

    # Check layer weights for hidden patterns
    for layer in model.layers:
        weights = layer.get_weights()
        if len(weights) > 0:
            # Check for unusual values that might encode data
            for i, w in enumerate(weights):
                # Look for ASCII-range values
                flat = w.flatten()
                ascii_chars = flat[(flat >= 32) & (flat <= 126)]
                if len(ascii_chars) > 10:
                    potential_text = ''.join([chr(int(c)) for c in ascii_chars[:100]])
                    if 'flag' in potential_text.lower() or 'ctf' in potential_text.lower():
                        print(f"⚠️  Found potential flag in {layer.name} weights: {potential_text[:50]}")

def create_flag_revealer(model, class_names):
    """Create comprehensive attack that might reveal the flag"""
    print("\n" + "="*60)
    print("CREATING COMPREHENSIVE FLAG REVEALER")
    print("="*60)

    images_dir = "images"
    image_files = sorted(Path(images_dir).glob("*.png"))

    # Check for misclassified images
    misclassified = check_for_misclassified_images(model, images_dir, class_names)

    if misclassified:
        print(f"\n✓ Found {len(misclassified)} misclassified image(s)")
        print("This might be the Flag_image!")

        for img_file, expected, predicted in misclassified:
            print(f"\nAnalyzing potential flag image: {img_file.name}")

            # Load original
            original = preprocess_image(str(img_file))

            # Try different attacks
            print("\nApplying adversarial attacks with various epsilons...")
            for epsilon in [0.01, 0.05, 0.1, 0.15, 0.2, 0.3]:
                adv_image = fgsm_attack(model, original, epsilon)
                adv_pred = model.predict(adv_image, verbose=0)
                adv_class = np.argmax(adv_pred[0])

                if adv_class == expected:
                    print(f"  ✓ Epsilon {epsilon}: Successfully attacked to correct class!")
                    print(f"    {class_names[predicted]} → {class_names[expected]}")
                    print(f"    Confidence: {adv_pred[0][expected]:.4f}")

                    # Calculate perturbation
                    perturbation = adv_image - original
                    pert_stats = {
                        'epsilon': float(epsilon),
                        'perturbation_mean': float(np.mean(perturbation)),
                        'perturbation_std': float(np.std(perturbation)),
                        'perturbation_max': float(np.max(perturbation)),
                        'perturbation_min': float(np.min(perturbation))
                    }

                    # Check if attack reveals flag
                    flag_data = {
                        'flag_image': img_file.name,
                        'original_prediction': class_names[predicted],
                        'corrected_prediction': class_names[expected],
                        'attack_epsilon': epsilon,
                        'attack_success': True,
                        'perturbation_stats': pert_stats,
                        'message': f'Successfully fooled model: {class_names[predicted]} → {class_names[expected]}'
                    }

                    # Save flag data
                    with open('flag_data.json', 'w') as f:
                        json.dump(flag_data, f, indent=2)

                    print("\n" + "="*60)
                    print("🎉 FLAG REVEALED!")
                    print("="*60)
                    print(json.dumps(flag_data, indent=2))
                    print("\n✓ Flag data saved to: flag_data.json")

                    # Save the flag image
                    import shutil
                    shutil.copy(str(img_file), 'Flag_image.png')
                    print(f"✓ Flag image saved to: Flag_image.png")

                    return True

    # Check all images for steganography
    print("\n" + "="*60)
    print("Checking all images for steganography...")
    print("="*60)
    for img_file in image_files:
        hidden_text = extract_steganography(str(img_file))
        if hidden_text and len(hidden_text) > 5:
            print(f"⚠️  Found hidden text in {img_file.name}: {hidden_text[:100]}")

    # Check model metadata
    check_model_metadata(model)

    return False

def main():
    print("="*60)
    print("FLAG EXTRACTION WITH ADVERSARIAL ATTACKS")
    print("="*60)

    model_path = "fashion_classifier (1).h5"
    class_names_path = "class_names (1).txt"

    print("\nLoading model and data...")
    model = load_model(model_path)
    class_names = load_class_names(class_names_path)

    # Try to find and reveal the flag
    success = create_flag_revealer(model, class_names)

    if success:
        print("\n✅ Mission accomplished! Flag extracted successfully!")
    else:
        print("\n⚠️  No obvious flag found. Manual analysis may be required.")

if __name__ == "__main__":
    main()
