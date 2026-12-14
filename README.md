# Diabetic Retinopathy Classifier
A deep learning web app for grading diabetic retinopathy severity from retinal fundus images using a ResNet-18 transfer learning model with integrated visual interpretability tools.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Dataset](https://img.shields.io/badge/Dataset-APTOS%202019-orange)
![Model](https://img.shields.io/badge/Model-CNN-green)
![Explainability](https://img.shields.io/badge/Explainability-Grad--CAM%20%7C%20SHAP-purple)

## 🚀 Live Demo
Try the deployed Streamlit app:  
🔗 https://diabetic-retinopathy-classifier-globaladsnap.streamlit.app/  

[![Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://diabetic-retinopathy-classifier-globaladsnap.streamlit.app/)

> ⚠️ **Not for clinical use.** This is a research and education prototype, not a medical device. It must not be used to diagnose, screen, triage or make treatment decisions. **Do not upload real patient images or any identifiable data to the public demo**: uploads are processed on a third-party host.

## Overview
This project implements an explainable deep learning system for automated grading of diabetic retinopathy (DR) from retinal fundus images using ResNet-18 transfer learning trained on the APTOS 2019 Blindness Detection dataset. The model predicts DR severity across five stages (0–4) and provides visual explanations using Grad-CAM and SHAP to highlight retinal regions influencing predictions. A Streamlit web application enables users to upload retinal images, obtain DR severity predictions, and inspect interpretability visualizations for research and educational purposes only.

---
## Intended Use

This project is intended as a **research and education prototype** demonstrating the application of deep learning techniques to retinal fundus images for diabetic retinopathy severity grading.

The system is designed for **educational purposes, technical evaluation, and exploratory analysis** only. It is **not** intended for diagnosis, screening, triage, patient prioritisation or any treatment decision, and must not be used with real patient data.

Any real-world clinical deployment would require **external validation, regulatory review, and prospective clinical evaluation**.

## Features
- ResNet-18 transfer learning model trained on the APTOS 2019 retinal dataset  
- Grad-CAM overlays to highlight regions influencing predictions  
- SHAP visualizations for pixel-level feature attribution  
- Streamlit interface for easy image upload and exploration  
- Downloadable Grad-CAM and SHAP visualization outputs
- Side-by-side comparison toggle for interpretability  

---
## Project structure
```
diabetic-retinopathy-classifier/
│
├── README.md                      # Project overview, setup, and usage
├── LICENSE                        # Open-source license
├── MODEL_CARD.md                  # Model card (performance, limits, intended use)
├── requirements.txt               # Python dependencies
│
├── data/                          # Dataset placeholders (not included)
│   └── README.md                  # Dataset source and download instructions
│
├── src/                           # Source code
│   ├── train.py                   # Model training script
│   ├── evaluate.py                # Model evaluation and metrics
│   ├── models.py                  # ResNet-18 architecture and model loading utilities 
│   └── app.py                     # Streamlit web application
├── visuals/                       # Selected visual results
│   ├── class_distribution.png     # Dataset class balance
│   ├── confusion_matrix.png       # Final confusion matrix
│   ├── loss_curve.png             # Training loss curve
│   ├── roc_auc_curve.png          # ROC-AUC curve
│   ├── gradcam_sample.png         # Representative Grad-CAM example
│   └── shap_sample.png            # Representative SHAP explanation
│
└── report/
    └── Diabetic_Retinopathy_AI_Decision_Support_Report.pdf

                                  # Final project report (PDF)
```

---
## Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/global-ad-snap/diabetic-retinopathy-classifier.git
cd diabetic-retinopathy-classifier
```

### 2. Create a virtual environment
```
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
```

### 3. Install dependencies
```
pip install -r requirements.txt
```

### 4. Launch the Streamlit app
```
streamlit run src/app.py
```

> Note: The trained checkpoint `best_model.pth` (ResNet-18, lowest validation loss) is included for research reproducibility only.
> It can also be reproduced with `train.py`. Only load checkpoints from sources you trust; prefer `torch.load(path, map_location="cpu", weights_only=True)` with a state dict.

## Usage (Local Demo)

1. Activate the virtual environment:
   ```bash
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run src/app.py
   ```
4. Open the app in your browser:
   ```bash
   http://localhost:8501
   ```
5. Upload a retinal image (PNG, JPG, JPEG) to:

     - View predicted diabetic retinopathy class
     - Visualize Grad-CAM heatmaps
     - Inspect SHAP pixel attributions
     - Downloadable visualizations

---
## Results & Screenshots

The following visualizations illustrate how the model interprets retinal images to make predictions:

| **Grad-CAM Overlay** | **SHAP Explanation** |
|----------------------|----------------------|
| ![Grad-CAM](visuals/gradcam_sample.png) | ![SHAP](visuals/shap_sample.png) |

On the examples shown, the highlighted regions appear to overlap retinal structures rather than the background. This is anecdotal and has not been tested systematically.

**Grad-CAM Overlay**  
Highlights the spatial regions most influential in the model’s decision, using class-specific activation maps.

**SHAP Explanation**  
Reveals pixel-level contributions to the prediction, offering a granular view of feature importance.

These interpretability tools provide complementary insights:

- **Grad-CAM** shows *where* the model is looking.  
- **SHAP** shows which pixels most changed the model's output (not a causal explanation).

Together, they support model inspection and error analysis. They have not been validated against clinician-annotated lesions and should not be treated as clinical explanations.

Interpretability methods are applied post-hoc and reflect model behavior on the provided examples rather than causal clinical reasoning.

Interpretability outputs should be interpreted as tools for model transparency and error analysis rather than explanations of underlying disease pathology.

---
## Tech Stack

- **Framework**: Streamlit  
- **Model**: ResNet-18 transfer learning model (PyTorch), fine-tuned on the APTOS 2019 dataset 
- **Visualization**: Grad-CAM (TorchCAM), SHAP  
- **Data**: APTOS 2019 Blindness Detection Dataset  
- **Tools**: PIL, matplotlib, numpy, torchvision  

---
## Model Info

**Validation results (n = 586, APTOS 2019 split used for checkpoint selection):** accuracy 77.8%, weighted F1 0.784, Cohen's kappa 0.674, quadratic weighted kappa 0.888, macro AUC ≈ 0.94. Referable-DR (grade ≥ 2) sensitivity is 83.7% and 23% of proliferative cases are graded as moderate or lower. There is no external or prospective validation. See [MODEL_CARD.md](MODEL_CARD.md).

- **Architecture**: ResNet-18 (Transfer Learning)  
- **Input Size**: 224 x 224  
- **Classes**: No DR, Mild, Moderate, Severe, Proliferative DR  
- **Training Dataset**: APTOS 2019
- **Framework**: PyTorch

### Environment
- Python 3.9 or 3.10 recommended
- PyTorch (CPU or CUDA)

---
## Consulting Use Case

This project demonstrates capabilities relevant to:

- Medical imaging AI prototyping
- Deep learning model development for healthcare data
- Model interpretability using Grad-CAM and SHAP
- Interactive explainability demos using Streamlit
- Technical documentation and reporting for healthcare AI projects

In a consulting context, this work would be delivered as a **research prototype**, accompanied by documentation outlining model performance, limitations, and ethical considerations.

---
## Requirements Before Any Clinical Use

This prototype is **not deployable** in its current form. Reported performance misses a substantial share of advanced disease (referable-DR sensitivity 83.7%; 23% of proliferative cases graded moderate or lower). Any future clinical work would first need:

- Better performance on severe and proliferative disease, with an operating point chosen for sensitivity
- Results on a held-out test set and on external datasets from other sites and camera types
- Subgroup, calibration and image-quality evaluation
- Prospective evaluation with clinician oversight
- Data protection, auditability and reproducibility controls
- Regulatory review and authorisation where applicable

---
## Clinical Impact

No clinical or operational impact has been measured. Potential benefits (earlier referral, reduced specialist workload) are hypotheses that would need prospective evaluation. At the current performance, in particular the missed advanced cases, the model is not suitable for screening or triage.

---
## Validation & Reliability Considerations

### Dataset Limitations

Results are dependent on dataset scope, quality, and representativeness. Potential limitations include sample bias, missing data, and historical data constraints. External validation on independent datasets would be required before operational deployment.

### Model Validation Approach

- 2,930 of the 3,662 labelled APTOS images were used (selection criteria not documented)
- Stratified-style 80/20 split: **2,344 training and 586 validation** images
- The validation split also selected the saved checkpoint (lowest validation loss, epoch 4), so results are optimistic
- **No separate test set and no external validation**
- Class-weighted loss and augmentation were used to reduce the effect of class imbalance

These steps give a rough estimate of performance on similar data but do not replace real-world validation.

### Clinical / Operational Validation Requirements

For healthcare or high-stakes applications, additional validation typically includes:

- Prospective evaluation in operational settings
- Clinical or domain expert review
- Workflow compatibility testing
- Safety and performance monitoring after deployment

Formal regulatory approval may be required depending on jurisdiction and intended use.

### Performance Interpretation

Model outputs should be interpreted cautiously:

- Predictions support, not replace, expert decision-making
- Performance metrics reflect dataset conditions

---
## Client-Ready Deliverables 
In a real-world consulting engagement, this project would be delivered as:
- Cleaned and documented dataset
- Trained ML model with documented validation-split results
- Model performance report with limitations
- Explainability artifacts (SHAP / Grad-CAM where applicable)
- Interactive demo or dashboard (Streamlit)
- Model card and risk & limitation documentation

---


## License

This project is licensed under the **MIT License**.  
See the [LICENSE](LICENSE) file for details.


## Disclaimer

This project does **not constitute medical advice, diagnosis, or treatment recommendations**. The model was trained and evaluated on a retrospective dataset (APTOS 2019) and may not generalize to different populations, imaging devices, or clinical settings.

Model predictions are probabilistic and subject to limitations related to data quality, sampling bias, and model assumptions. The interpretability outputs (Grad-CAM and SHAP) reflect post-hoc model behavior and should not be interpreted as causal clinical reasoning.

This project is **not a certified medical device** and must not be used for clinical decision-making.

## Author

**Medical AI & Healthcare Data Science Consultant**

Physician (MBBS) with a Master’s (Global Communication) and professional training in Machine Learning, Deep Learning, Natural Language Processing, and AI for Medicine. I help healthcare startups, researchers, and digital health teams apply machine learning to build clinical risk models, analyze medical data, and prototype AI-driven decision-support systems, translating real-world healthcare data into actionable insights.
