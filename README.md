# 🎤 AI-Based Lip Reading System
### Recognize Spoken Words by Analyzing Spatio-Temporal Lip Movements from Silent Video Feeds

---

## 📋 Project Overview

This project builds a deep learning system that reads lips from **silent video**. 
Given a short video clip of a person's mouth, the model predicts which word was spoken — 
without any audio.

---

## 🧠 Architecture

```
Input Video Clip
  (batch_size, 30 frames, 64×64 pixels, RGB)
         ↓
┌─────────────────────────────────────────────┐
│  TimeDistributed(CNN)  [Lab07 / Lab08]       │
│  • Applied to each frame independently       │
│  • Extracts: lip shape, teeth visibility,    │
│    tongue position, opening width           │
│  Output: (batch, 30, 256) feature vectors   │
└─────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────┐
│  Bidirectional LSTM  [Lab09]                 │
│  • Models HOW lips move over time            │
│  • Bidirectional: reads sequence forward    │
│    AND backward for better context          │
│  Stack: BiLSTM(256) → BiLSTM(128)           │
└─────────────────────────────────────────────┘
         ↓
┌─────────────────────────────────────────────┐
│  Classification Head  [Lab05 / Lab06]        │
│  • Dense(128, relu) + Dropout(0.4)          │
│  • Dense(10, softmax) → word probabilities  │
└─────────────────────────────────────────────┘
         ↓
Predicted Word (one of 10 classes)
```

---

## 📚 Lab Concepts Used

| Lab | Concept | How It's Used Here |
|-----|---------|-------------------|
| **Lab05** | Custom Dense layer (`tf.Module`), GradientTape, map/batch/shuffle | Data pipeline & custom layers |
| **Lab06** | Keras Sequential & Functional API | Building the full model |
| **Lab07** | CNN (Conv2D, MaxPooling, Dropout) | Spatial feature extraction per frame |
| **Lab08** | Transfer Learning (freeze → fine-tune) | Using MobileNetV2 for better features |
| **Lab09** | LSTM + Bidirectional LSTM | Temporal lip movement modeling |

---

## 🗂️ File Structure

```
lip_reading_project/
│
├── LipReading_Project.ipynb   ← Main notebook (run this in Colab)
├── lip_reading_model.py       ← Python module with all classes/functions
└── README.md                  ← This file
```

---

## 🚀 How to Run (Google Colab)

1. Upload `LipReading_Project.ipynb` to Google Colab
2. Run all cells in order
3. The notebook will:
   - Create a synthetic dataset (simulating lip videos)
   - Build the CNN + BiLSTM model
   - Train for 10 epochs with early stopping
   - Plot accuracy/loss curves
   - Run hyperparameter experiments
   - Demonstrate fine-tuning with Transfer Learning
   - Show a prediction example

---

## 🔬 Hyperparameter Experiments

Following Lab05's exercise, we compare:

| Configuration | LSTM Units | BiLSTM | LR | Expected Result |
|---|---|---|---|---|
| Baseline LSTM | 128 | ✗ | 0.001 | Lower accuracy |
| BiLSTM small | 128 | ✓ | 0.001 | Better context |
| BiLSTM large | 256 | ✓ | 0.001 | Higher capacity |
| BiLSTM low LR | 256 | ✓ | 0.0001 | More stable training |

---

## 📊 Transfer Learning Strategy (Lab08)

**Step 1 — Feature Extraction (Frozen base):**
```python
base = MobileNetV2(include_top=False, weights='imagenet')
base.trainable = False   # Freeze all base layers
# Train only the new head (Dense + LSTM + output)
```

**Step 2 — Fine-Tuning (Unfreeze all):**
```python
for layer in model.layers:
    layer.trainable = True
# Recompile with very low LR (1e-5) to avoid destroying pretrained weights
model.compile(optimizer=Adam(1e-5), ...)
```

---

## 🌐 Production Improvements

For a real-world system, you would:

1. **Real Dataset**: Use [GRID Corpus](http://spandh.dcs.shef.ac.uk/gridcorpus/) 
   or [LRW](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/) dataset

2. **Preprocessing Pipeline**:
   - Face detection (OpenCV / MediaPipe)
   - Lip region cropping (landmark detection)
   - Resize to 64×64, normalize

3. **Advanced Architecture**:
   - 3D CNN for spatio-temporal features
   - Attention mechanism over LSTM outputs
   - CTC (Connectionist Temporal Classification) loss for sentences

4. **Data Augmentation**:
   - Random brightness/contrast (lighting changes)
   - Horizontal flip
   - Time stretching (different speech rates)

---

## 👥 Team Info

- **Project**: AI-Based Lip Reading System  
- **Supervisor**: م. حبيبة محمد  
- **Subject**: Deep Learning Lab  

---

## 📖 References

1. Chung, J.S., & Zisserman, A. (2016). *Lip Reading in the Wild*. ACCV.
2. Assael, Y., et al. (2016). *LipNet: End-to-End Sentence-level Lipreading*. NIPS.
3. TensorFlow Documentation: https://www.tensorflow.org/
4. Course Lab notebooks (Lab05–Lab09)
