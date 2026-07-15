# Predicting Attention by Facial Emotions (PAFE)

This repository hosts **PAFE (Predicting Attention using Facial Emotions)**, a machine learning-based system developed as a **3-member group summer internship project**. 
The objective of this project is to track, model, and predict human attention levels by analyzing facial expressions, eye movements, and spatial dynamics from raw video feeds.

# 📌 Project Overview & Probing Pipeline
Instead of continuous tracking, this project uses a structured probing mechanism to collect ground-truth labels alongside raw video data.
## Video Timeline (40-second blocks)

|--------------------------------------------------[PROBE]
                                 ^
                      Analyzed 10s window (30-40s)
                      - 300 Frames extracted
                      - Downsampled to 30 frames (1 frame per 10-frame window)


**The Probe:** During video sessions, participants responded to an interactive prompt occurring every **40 seconds**, asking them to self-report their attentiveness (e.g., **Attentive, Not Attentive, or Don't Know**).
**Temporal Windowing:** For each probe, we extracted raw video frames from the **10-second window immediately preceding the prompt (seconds 30 to 40 of that block)**. At **30 FPS**, this yielded **300 frames per probe**.
**Downsampling Strategy:** To maintain computational efficiency, we downsampled the **300 frames** by chunking them into **10-frame windows (totaling 30 windows)** and selecting exactly **1 representative frame from each window**.
**Data Cleansing:** Missing data from frames where detection failed (due to poor lighting conditions) was thoroughly cleaned. A total of **42 incomplete rows** were removed, leaving a clean dataset of **1005 samples across 78 distinct features**.

# 🛠️ Multi-Modal Feature Extraction

Features were extracted from the downsampled `.png` frames across four key domains:
**Eye Aspect Ratio (EAR):** Extracted using **MediaPipe** to calculate left, right, and average EAR values to capture blink rates and micro-sleep indicators.
**Facial Emotions:** Extracted via **DeepFace** (configured with the robust **SSD face detector**) to compute real-time emotional probabilities.
**Note:** Poor lighting conditions occasionally caused frames to miss detection.
**Gaze Tracking:** Modeled eye-gaze vectors and positional coordinates to determine the focus direction of the participant.
**Head Movement:** Extracted using **dlib combined with the pnp  algorithm** to track rotation, pitch, and yaw movements of the head.

# 📊 Dataset Distribution & The Imbalance Challenge
After aggregating individual participant CSV files probe-wise, we analyzed the total class distribution. The dataset exhibited a significant class imbalance toward attentive states:
* **Total Samples (Cleaned):** 1005
* **Total Features:** 78
* **Label 1 (Attentive/Focused):** 765 samples (~76.12%)
* **Label 0 (Not Attentive/Distracted):** 240 samples (~23.88%)
Because the dataset was skewed, individual-participant modeling (which initially favored KNN) did not generalize well across all participants combined.
 To combat this, we applied **SMOTE (Synthetic Minority Over-sampling Technique)** to balance class weights prior to train-test splitting.

# 📈 Experimental Results & Model Performance

We ran model evaluations across three primary conditions:

* Without SMOTE
* With SMOTE (60-40 Split)
* With SMOTE (70-30 Split)
# 1. Baseline Performance (Without SMOTE)

Without balancing the data, **KNN emerged as the strongest baseline classifier overall**, though it struggled to generalize predictions for the minority class (Label 0).

| Classifier          | Accuracy | Precision | Recall | F1 Score | AUROC Score |
| ------------------- | -------: | --------: | -----: | -------: | ----------: |
| KNN (Best Baseline) |   75.12% |    80.47% | 88.89% |   84.47% |      68.72% |
| Random Forest       |   72.14% |    83.92% | 78.43% |   81.08% |      69.66% |
| Gradient Boosting   |   72.64% |    78.82% | 87.58% |   82.97% |      66.23% |
| SVM                 |   56.72% |    82.35% | 54.90% |   65.88% |      68.00% |


# 2. Balanced Performance (With SMOTE - 60/40 Split)

Applying SMOTE and using a **60-40 train-test split** significantly boosted performance across ensemble methods, with **Random Forest taking the lead**.

| Classifier           | Accuracy | Precision | Recall | F1 Score | AUROC Score |
| -------------------- | -------: | --------: | -----: | -------: | ----------: |
| Random Forest (Best) |   77.11% |    82.42% | 88.89% |   85.53% |      69.51% |
| Gradient Boosting    |   71.14% |    79.50% | 83.66% |   81.53% |      65.74% |
| SVM                  |   69.65% |    81.94% | 77.12% |   79.46% |      66.52% |
| KNN                  |   67.16% |    85.95% | 67.97% |   75.91% |      70.68% |


# 3. Balanced Performance (With SMOTE - 70/30 Split)

A **70-30 train-test split combined with SMOTE** generated our absolute best results, where **Random Forest achieved an impressive 95.42% Recall for attention tracking**.

| Classifier           | Accuracy | Precision | Recall | F1 Score | AUROC Score |
| -------------------- | -------: | --------: | -----: | -------: | ----------: |
| Random Forest (Best) |   80.10% |    81.56% | 95.42% |   87.95% |      70.68% |
| Logistic Regression  |   76.12% |    81.44% | 88.89% |   85.00% |      64.30% |
| SVM                  |   75.62% |    79.55% | 91.50% |   85.11% |      67.67% |
| KNN                  |   70.65% |    81.76% | 79.08% |   80.40% |      68.63% |


# 📄 License

This project is intended for academic and educational purposes.

#Group members
1.Vibha Sharma
2.KirtiGupta
3.Seerat Kaur Bajwa
