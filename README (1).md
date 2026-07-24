# Project | Deep Learning: Image Classification using CNN and Transfer Learning

## Task Description

In this project, students will first build a **Convolutional Neural Network (CNN)** model from scratch to classify images from a given dataset into predefined categories. Then, they will implement a **transfer learning approach** using a pre-trained model. Finally, students will **compare the performance** of the custom CNN and the transfer learning model based on evaluation metrics and analysis.

## Dataset

The dataset for this task is the CIFAR-10 dataset, which consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. You can download the dataset from [here](https://www.cs.toronto.edu/~kriz/cifar.html).

## Assessment Components

1. **Data Preprocessing**
   * Data loading and preprocessing (e.g., normalization, resizing, augmentation).
   * Create visualizations of some images, and labels.
2. **Model Architecture**
   * Design a CNN architecture suitable for image classification.
   * Include convolutional layers, pooling layers, and fully connected layers.
3. **Model Training**
   * Train the CNN model using appropriate optimization techniques (e.g., stochastic gradient descent, Adam).
   * Utilize techniques such as early stopping to prevent overfitting.
4. **Model Evaluation**
   * Evaluate the trained model on a separate validation set.
   * Compute and report metrics such as accuracy, precision, recall, and F1-score.
   * Visualize the confusion matrix to understand model performance across different classes.
5. **Transfer Learning**
   * Perform transfer learning with your chosen pre-trained models i.e., you will probably try a few and choose the best one (e.g., VGG16, Inception, ResNet trained on ImageNet)
      * You may find this [link](https://www.tensorflow.org/tutorials/images/transfer_learning_with_hub) helpful.
      * [This](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) is the Pytorch version.
   * Train and evaluate the transfer learning model.
   * Compare its performance against your custom CNN.
   * Discuss advantages and trade-offs of using transfer learning over building a model from scratch.
6. **Code Quality**
   * Well-structured and commented code.

## Submission Details

* Deadline for submission: end of the week or as communicated by your teaching team.
* Submit the following:
   1. Python code files (`*.py`, `ipynb`) containing the model implementation and training process.
   2. Any additional files necessary for reproducing the results (e.g., requirements.txt, README.md).
   3. PPT presentation

## Additional Notes

* Students are encourage to experiment with different architectures, hyper-parameters, and optimization techniques.
* Provide guidance and resources for troubleshooting common issues during model training and evaluation.
* Students will discuss their approaches and findings in class during assessment evaluation sessions.

---

## My Solution

### Approach

Three models were built and evaluated on CIFAR-10:

- **Model 1 (Base CNN)**: 2 Conv+Pooling blocks with Dropout regularization.
- **Model 2 (Deep CNN)**: 3 Conv+Pooling blocks with BatchNormalization and Dropout.
- **Model 3 (Transfer Learning — DenseNet121)**: pre-trained on ImageNet, evaluated across three configurations:
  - *Feature Extraction*: backbone fully frozen, only new top layers trained.
  - *Fine-Tuning 27%*: last 114 of 427 DenseNet121 layers unfrozen.
  - *Fine-Tuning 30%*: last 128 of 427 DenseNet121 layers unfrozen.

### Preprocessing

- Pixel normalization (`/255.0`) and one-hot encoding of labels for the custom CNN pipeline.
- A separate preprocessing pipeline was used for DenseNet121: images resized from 32x32 to 96x96 (the model's minimum input size) and processed with `preprocess_input` to match DenseNet121's expected input distribution from ImageNet training.
- Both CNNs used `EarlyStopping` (patience=5, monitoring `val_loss`) to prevent overfitting; fine-tuning runs did not use early stopping (see Key Findings).

### Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Model 3 (Fine-Tuning 30%) | 0.9128 | 0.9130 | 0.9128 | 0.9128 |
| Model 3 (Fine-Tuning 27%) | 0.9118 | 0.9120 | 0.9118 | 0.9118 |
| Model 3 (Feature Extraction) | 0.8528 | 0.8536 | 0.8528 | 0.8522 |
| Model 2 (Deep CNN) | 0.7357 | 0.7467 | 0.7357 | 0.7346 |
| Model 1 (Base CNN) | 0.7343 | 0.7334 | 0.7343 | 0.7313 |

**Overfitting gap (train − validation, lower is better):**

| Model | Accuracy Gap | Loss Gap |
|---|---|---|
| Model 1 (Base CNN) | 0.080 | 0.290 |
| Model 2 (Deep CNN) | 0.115 | 0.398 |
| Model 3 (Feature Extraction) | 0.061 | 0.204 |
| Model 3 (Fine-Tuning 27%) | 0.087 | 0.262 |
| Model 3 (Fine-Tuning 30%) | 0.087 | 0.264 |

### Key Findings

- **Transfer learning clearly outperformed both custom CNNs**: Model 3 (Fine-Tuning 30%) reached 91.28% accuracy versus 73.4–73.6% for the from-scratch models — a +17.7 point improvement.
- **Deeper ≠ better in this case**: Model 2's extra Conv block and BatchNormalization did not produce a meaningful accuracy gain over Model 1 (+0.14 points) and instead increased the overfitting gap substantially (Accuracy Gap 0.115 vs. 0.080). Added architectural complexity does not guarantee better generalization.
- **Fine-tuning showed diminishing returns beyond ~27% of unfrozen layers**: 27% and 30% produced nearly identical results (91.18% vs. 91.28% accuracy; identical 0.087 overfitting gap), suggesting the additional unfrozen layers captured largely redundant, already-generic features.
- **`cat` was the hardest class across every model**, most frequently confused with `dog` — a pattern that fine-tuning reduced (211 → ~164 combined misclassifications between the two classes) but never fully eliminated, likely due to CIFAR-10's low 32x32 resolution limiting fine-grained visual detail.
- Fine-tuning runs did not use early stopping; training accuracy reached ~99.7% by the final epoch while validation accuracy plateaued around 90–91%, indicating overfitting in the final epochs that a stopping criterion could likely mitigate.

### Transfer Learning vs. Building From Scratch: Advantages and Trade-offs

**Advantages of transfer learning:**
- Substantially higher accuracy with far less training (5 epochs for feature extraction vs. 20–30 for the custom CNNs) by reusing visual features already learned from millions of ImageNet images.
- Better generalization overall: even the best transfer learning configuration (30% fine-tuning) had a lower overfitting gap than Model 2, despite reaching much higher accuracy.

**Trade-offs:**
- Higher per-image computational cost: DenseNet121 requires 96x96 inputs (9x more pixels than CIFAR-10's native 32x32) and a much larger parameter count, making training and inference slower per sample.
- Less architectural control: the backbone's structure is fixed; adapting it to a new task is limited to choosing which layers to unfreeze rather than designing the network from scratch.
- Risk of overfitting reappears once fine-tuning unfreezes backbone layers — feature extraction alone was the most stable configuration, but fine-tuning was needed to reach the highest accuracy, illustrating a direct capacity-vs-generalization trade-off.

### How to Run

1. Open `Cifar_10_Project.ipynb` in Google Colab.
2. Mount Google Drive when prompted (used to cache the CIFAR-10 dataset and store trained models — see cells 1–2).
3. Run all cells sequentially. Note the `RETRAIN_DENSENET` flag in the Model 3 (Feature Extraction) section: set to `False` (default) to load the pre-trained model from Drive instead of retraining from scratch.
4. Trained models (`.keras` files) are saved to Drive rather than committed to this repository, to keep the repo lightweight — file sizes range from ~2 MB to ~83 MB per model.

### Tech Stack

Python, TensorFlow/Keras, scikit-learn, pandas, matplotlib, seaborn, NumPy, Google Colab, Google Drive.
