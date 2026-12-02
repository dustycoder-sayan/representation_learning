import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10, mnist

# Load raw datasets
(x_train_c, y_train_c), (x_test_c, y_test_c) = cifar10.load_data()
(x_train_m, y_train_m), (x_test_m, y_test_m) = mnist.load_data()

# Preprocess CIFAR-10 (Grayscale -> 28x28 -> Normalize)
def prep_cifar(imgs):
    gray = tf.image.rgb_to_grayscale(imgs)
    resized = tf.image.resize(gray, [28, 28])
    return (tf.cast(resized, tf.float32) / 255.0).numpy()

# Preprocess MNIST (Add channel -> Normalize)
def prep_mnist(imgs):
    expanded = tf.expand_dims(imgs, axis=-1)
    return (tf.cast(expanded, tf.float32) / 255.0).numpy()

# Save all processed arrays into one file
np.savez_compressed(
    "processed_datasets.npz",
    x_train_cifar=prep_cifar(x_train_c),
    y_train_cifar=y_train_c.squeeze(), # Flatten labels from (N, 1) to (N,) to match MNIST
    x_test_cifar=prep_cifar(x_test_c),
    y_test_cifar=y_test_c.squeeze(),
    x_train_mnist=prep_mnist(x_train_m[:50000]),
    y_train_mnist=y_train_m[:50000],
    x_test_mnist=prep_mnist(x_test_m),
    y_test_mnist=y_test_m
)

print("Saved successfully to processed_datasets.npz!")
