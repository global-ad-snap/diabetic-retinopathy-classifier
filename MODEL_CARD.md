# Model Card — Diabetic Retinopathy Severity Classifier

## Model Details
- **Name:** DR Severity Classifier (research prototype)
- **Architecture:** ResNet-18 (ImageNet transfer learning) with a custom classification head, 5 outputs
- **Input:** RGB fundus image resized to 224 × 224
- **Output:** 5-class DR grade (0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative)
- **Framework:** PyTorch
- **Weights file:** `best_model.pth` (checkpoint with lowest validation loss)
- **Explainability:** Grad-CAM (TorchCAM) and SHAP, post-hoc only

## Intended Use
Research, education and portfolio demonstration of explainable medical-image classification. **Not** a medical device. Not for diagnosis, triage, screening or any treatment decision. Do not upload real patient images to the public demo.

## Training Data
- APTOS 2019 Blindness Detection (Kaggle), retrospective, single source
- Images used: 2,930 of the 3,662 labelled APTOS images (selection criteria not documented)
- Split: **2,344 training + 586 validation** (validation class counts are 20% of each class, consistent with a stratified split); no separate test set
- Class counts across the 2,930 images: 0 = 1,434; 1 = 300; 2 = 808; 3 = 154; 4 = 234
- Strong class imbalance; weighted cross-entropy and augmentation used

## Evaluation
- **Set:** held-out validation split, n = 586 (the same split used to select the best checkpoint, so figures are optimistic)
- **Not done:** no independent test set, no external dataset, no prospective study

### Overall (validation, n = 586)
| Metric | Value |
|---|---|
| Accuracy | 77.8% (95% CI 74.3–81.0) |
| Weighted F1 | 0.784 |
| Macro F1 | 0.652 |
| Cohen's kappa (unweighted) | 0.674 |
| Quadratic weighted kappa | 0.888 |
| Macro one-vs-rest AUC | ≈ 0.94 |
| Predictions within one grade | 96.1% |

### Per class (validation)
| Grade | Support | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| 0 No DR | 287 | 0.96 | 0.96 | 0.96 | 0.99 |
| 1 Mild | 60 | 0.49 | 0.75 | 0.60 | 0.92 |
| 2 Moderate | 161 | 0.80 | 0.56 | 0.66 | 0.93 |
| 3 Severe | 31 | 0.33 | 0.58 | 0.42 | 0.94 |
| 4 Proliferative | 47 | 0.69 | 0.57 | 0.63 | 0.93 |

### Clinically framed thresholds (derived from the confusion matrix)
| Question | Sensitivity | Specificity | Missed |
|---|---|---|---|
| Any DR (grade ≥ 1) | 96.0% (93.1–97.7) | 96.2% (93.3–97.8) | 12 of 299 |
| Referable DR (grade ≥ 2) | 83.7% (78.5–87.8) | 98.0% (95.9–99.0) | 39 of 239 |
| Sight-threatening (grade ≥ 3) | 74.4% (63.7–82.7) | 92.9% (90.3–94.8) | 20 of 78 |

**Safety-relevant finding:** 11 of 47 proliferative cases (23%) were graded as moderate or lower, and 9 of 31 severe cases (29%) were graded as moderate or lower. These are the highest-risk errors. A referable-DR sensitivity of 83.7% is below what screening programmes typically require, so this model is not suitable for screening or triage.

## Known Limitations
- No independent test set; selection of 2,930 of 3,662 images is undocumented
- Single public dataset, single validation split, no external validation
- Small sample sizes in grades 3 and 4 give wide confidence intervals
- Frequent confusion between adjacent grades, especially moderate ↔ mild and moderate ↔ severe
- Performance across devices, ethnic groups, ages, camera types and image quality is unknown
- Overlay: Grad-CAM and SHAP show model sensitivity, not clinical reasoning, and have not been validated against clinician-annotated lesions
- No uncertainty estimate or out-of-distribution/image-quality check; the model will return a grade for any image, including non-fundus images

## Ethical and Safety Considerations
- Risk of over-reliance on the predicted grade or the heatmap
- Risk of false reassurance from missed advanced disease
- Public demo: uploaded images are processed on a third-party host; do not upload identifiable patient data

## Intended-Use Statement
Research and education only. Any clinical use would require external and prospective validation, clinician oversight, a quality management system and regulatory authorisation.

## Version and Provenance
- Report v1 (Oct 2025) described a custom 128×128 CNN and a different confusion matrix. That description is superseded by this card, which matches the code and weights in this repository.
