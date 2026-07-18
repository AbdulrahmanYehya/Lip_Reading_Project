# Lip Reading Classifier

A computer vision classification model that reads visual speech (lip movement) rather than audio, built on a lightweight pretrained backbone.

## Stack
`TensorFlow` / `Keras` · `MobileNetV2` (transfer learning) · `matplotlib`

## Approach
- **Backbone:** `MobileNetV2`, pretrained on ImageNet, used via transfer learning — its depthwise-separable convolutions keep the model small and fast enough for near real-time inference on limited hardware, while still transferring strong low- and mid-level visual features to a domain-specific task.
- **Adaptation:** the classification head is replaced and fine-tuned on the lip-reading dataset, keeping most of the backbone's learned features intact.
- **Evaluation:** training/validation curves and final metrics are plotted to check for overfitting and convergence.

## Why transfer learning here
Lip-reading datasets are typically small relative to what's needed to train a CNN from scratch. Starting from MobileNetV2's ImageNet-pretrained weights lets the model reuse general visual feature extraction and focus its limited training data on learning the task-specific distinctions between lip shapes/movements, rather than re-learning basic edge and texture detection from zero.

## Why this project matters
Demonstrates applying transfer learning correctly on a constrained, domain-specific visual classification task — choosing a lightweight backbone appropriate for the deployment constraints rather than defaulting to the largest available model.
