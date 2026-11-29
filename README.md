This assignment is about representation learning using `Variants of Auto-Encoders`.  

Use Datasets -
1) the CIFAR10 dataset provided in Keras, after conversion to gray-level images
2) the MNIST handwritten gray-scale database! 
Rescale the datasets so that both contain 28x28 images, and normalize the intensity levels of datasets between 0 and 1. Both datasets have 50,000 training images and 10,000 test images.

Submit 3 ipynb files for Tasks 1-3, and a PDF report for Task 4 including samples images generated in Tasks 1-3. 
Ensure adequate training epochs and proper hyperparameters for arriving at proper conclusion!

## Task 1 
Perform standard PCA with the training dataset and identify principal components associated with top 28 eigenvalues (for the two datasets separately). Use these, train a logistic regression classifier to classify the images into 10 classes for each test dataset.  Display 10 randomly selected reconstructed test images for both datasets. Calculate the average per image PSNR in dB of reconstructed test images w.r.t. respective test images for each dataset.   Calculate classification accuracy on the PCA encoded test datasets with 5-fold cross validation [2 marks]

## Task 2
Train a single layer autoencoder with 28 hidden nodes with appropriate hidden activation function. Train a logistic regression classifier with the auto-encoded features for each dataset. Display 10 randomly selected reconstructed test images for both datasets. Calculate the average per image PSNR in dB of reconstructed test images w.r.t. respective test images for each dataset.   Calculate classification accuracy on the auto encoded test datasets with 5-fold cross validation [2 marks]

## Task 3
Design and train an appropriate deep convolutional autoencoder with 28-dimensional latent space. Train a logistic regression classifier with the latent features. Display 10 randomly selected reconstructed test images for both datasets. Calculate the average per image PSNR in dB of reconstructed test images w.r.t. respective test images for each dataset.   Calculate classification accuracy on the auto encoded test datasets with 5-fold cross validation [4 marks]

## Task 4
Compare the results obtained in Tasks 1-3 and share your observations regarding the results. [2 marks]