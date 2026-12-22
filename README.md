# Corn Leaf Disease Detection Using DCGAN and ResNet50

## Overview

A Java-based deep learning project for identifying corn leaf diseases using ResNet50 transfer learning, with a DCGAN architecture for synthetic image generation.

## Technologies Used

- Java 21
- Apache Maven
- Deeplearning4j
- ND4J
- DataVec

## Disease Categories

- Common Rust
- Northern Leaf Blight
- Gray Leaf Spot
- Healthy

## Project Structure

| File | Description |
|------|-------------|
| Main.java | Dataset preparation and image preprocessing |
| ResNetClassifier.java | ResNet50 transfer learning |
| ModelTraining.java | Training and evaluation |
| DiseasePrediction.java | Disease prediction |
| DCGAN.java | Generator and discriminator |
| ModelTest.java | Model initialization testing |

## Dataset

PlantVillage segmented corn leaf dataset.

- Training split — 80%
- Validation split — 20%
- Classification image size — 224 × 224
- DCGAN image size — 64 × 64
- Latent dimension — 100

## Installation

```bash
git clone -b java-version https://github.com/Yuvank04/corn-leaf-disease-detection.git
cd corn-leaf-disease-detection
mvn clean compile
```

## Test ResNet50

```bash
mvn exec:java "-Dexec.mainClass=com.corn.ModelTest"
```

## Test DCGAN

```bash
mvn exec:java "-Dexec.mainClass=com.corn.DCGAN"
```

## Prepare Dataset

```bash
mvn exec:java "-Dexec.mainClass=com.corn.Main" "-Dexec.args=dataset/segmented"
```

## Train Model

```bash
mvn exec:java "-Dexec.mainClass=com.corn.ModelTraining"
```

## Disease Prediction

```bash
mvn exec:java "-Dexec.mainClass=com.corn.DiseasePrediction" "-Dexec.args=leaf.jpg"
```

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Implementation Status

- ResNet50 initialization successfully tested.
- DCGAN generator and discriminator forward passes successfully tested.
- Classification training and evaluation code implemented.
- Full dataset training, prediction validation and adversarial DCGAN training pending.

## Author

**Yuvan K**  
B.E. Computer Science and Engineering  
Sathyabama Institute of Science and Technology