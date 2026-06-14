import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 14: TensorFlow Datasets (tfds) Loader")
    print("Goal: Load, inspect, and train on datasets via TFDS catalog")
    print("====================================================\n")

    # 1. Load MNIST via tfds.load
    print("Loading MNIST dataset from TensorFlow Datasets catalog...")
    (ds_train, ds_test), ds_info = tfds.load(
        'mnist',
        split=['train', 'test'],
        shuffle_files=True,
        as_supervised=True,
        with_info=True
    )

    # 2. Inspect Dataset Metadata
    print("\n--- Dataset Metadata Info ---")
    print(f"Name:             {ds_info.name}")
    print(f"Version:          {ds_info.version}")
    print(f"Features:         {ds_info.features}")
    print(f"Train samples:    {ds_info.splits['train'].num_examples}")
    print(f"Test samples:     {ds_info.splits['test'].num_examples}")
    class_names = ds_info.features['label'].names
    print(f"Class names:      {class_names}\n")

    # 3. Preprocess the Dataset Pipelines
    def normalize_img(image, label):
        """Converts image datatype and scales pixel values to [0.0, 1.0]."""
        return tf.cast(image, tf.float32) / 255.0, label

    # Train pipeline: map, cache, shuffle, batch, prefetch
    ds_train = ds_train.map(normalize_img, num_parallel_calls=tf.data.AUTOTUNE)
    ds_train = ds_train.cache()
    ds_train = ds_train.shuffle(10000)
    ds_train = ds_train.batch(128)
    ds_train = ds_train.prefetch(tf.data.AUTOTUNE)

    # Test pipeline: map, batch, cache, prefetch
    ds_test = ds_test.map(normalize_img, num_parallel_calls=tf.data.AUTOTUNE)
    ds_test = ds_test.batch(128)
    ds_test = ds_test.cache()
    ds_test = ds_test.prefetch(tf.data.AUTOTUNE)

    # 4. Build MLP model
    print("Building MLP model...")
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28, 1)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 5. Train the Model
    epochs = 3
    print("Training model on the TFDS loaded pipeline...")
    history = model.fit(
        ds_train,
        validation_data=ds_test,
        epochs=epochs,
        verbose=1
    )

    # Evaluate on validation/test set
    print("\nEvaluating model on the test pipeline...")
    eval_results = model.evaluate(ds_test, verbose=0)
    print(f"Test Loss:     {eval_results[0]:.4f}")
    print(f"Test Accuracy: {eval_results[1]*100:.2f}%\n")

    # 6. Predictions & Visualizations
    print("Generating validation plot...")
    
    # Grab one batch of test images and labels
    for test_images, test_labels in ds_test.take(1):
        test_images_np = test_images.numpy()
        test_labels_np = test_labels.numpy()
        break
        
    predictions = model.predict(test_images_np, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)

    # Plot Layout: Left (Training Curves), Right (Predictions Showcase)
    fig = plt.figure(figsize=(15, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Left: Plot Accuracy / Loss curves
    epochs_range = range(1, epochs + 1)
    ax1.plot(epochs_range, history.history['loss'], 'o-', label='Train Loss', color='#1a73e8')
    ax1.plot(epochs_range, history.history['val_loss'], 's-', label='Test (Val) Loss', color='#d93025')
    ax1.set_title('Training and Validation Loss', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()

    # Right: Display 8 predictions
    ax2.axis('off')
    ax2.set_title('TFDS Sample Test Predictions', fontsize=12, fontweight='bold', pad=10)
    
    for idx in range(8):
        r = idx // 4
        c = idx % 4
        
        inset_ax = ax2.inset_axes([c * 0.25, 1.0 - (r + 1) * 0.45, 0.22, 0.4])
        # Display image (remove the last channel dimension for plot)
        img = test_images_np[idx].squeeze()
        inset_ax.imshow(img, cmap='gray')
        inset_ax.axis('off')
        
        p = pred_classes[idx]
        t = test_labels_np[idx]
        color = '#1e8e3e' if p == t else '#d93025'
        inset_ax.set_title(f"Pred: {p}\nTrue: {t}", color=color, fontsize=10, fontweight='bold')

    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'tfds_loader_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
