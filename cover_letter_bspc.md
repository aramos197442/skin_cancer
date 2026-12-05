# Cover Letter — Biomedical Signal Processing and Control (Elsevier)

**Date:** November 29, 2026  
**To:** The Editor-in-Chief, *Biomedical Signal Processing and Control* (Elsevier)  
**Subject:** Submission of Original Research Manuscript: *"Hybrid Multimodal Deep Learning and Handcrafted Dermoscopic Feature Fusion with Lesion-Grouped Validation and Clinical Threshold Optimization for Multiclass Skin Cancer Classification"*

Dear Editor-in-Chief,

We are pleased to submit our original research manuscript entitled **"Hybrid Multimodal Deep Learning and Handcrafted Dermoscopic Feature Fusion with Lesion-Grouped Validation and Clinical Threshold Optimization for Multiclass Skin Cancer Classification"** for consideration for publication in *Biomedical Signal Processing and Control*.

### Biomedical Relevance and Scientific Originality
Automated classification of dermatoscopic images on benchmark repositories such as HAM10000 ($N=13,354$ images across 7,470 unique lesions and 7 diagnostic categories in `marmal88/skin_cancer`) is frequently compromised in the literature by two critical methodological flaws: (1) duplicate-lesion data leakage caused by image-level splitting without grouping by `lesion_id`, and (2) reporting mean One-vs-Rest (OvR) binary accuracy ($\sim 88\text{--}95\%$) as if it were exact multiclass accuracy under severe class imbalance (66.86% benign nevi).

In this study, we address these challenges through a leak-free, end-to-end biomedical image processing and deep learning framework:
1. **Strict Lesion-Grouped Partitioning & Metric Disambiguation:** We enforce zero `lesion_id` overlap across 69.8% training ($N=9,326$; 5,231 lesions), 14.8% validation ($N=1,975$; 1,120 lesions), and 15.4% hold-out test partitions ($N=2,053$; 1,119 lesions), and provide the exact algebraic relationship linking global multiclass accuracy and mean OvR binary accuracy.
2. **Systematic Progression and Ablation from Handcrafted Semiotics to Hybrid Deep Learning:** We quantify the incremental contribution and trade-offs of morphological hair removal (DullRazor), chromatic (RGB/HSV), textural (GLCM/LBP), and morphological (Otsu + log-transformed Hu moments) descriptors in a Random Forest baseline (and leak-free `SMOTEENN` resampling) before fusing the 27 active non-zero-variance ABCD descriptors with an ImageNet-pretrained **EfficientNetV2B0** backbone.
3. **Rigorous Multi-Seed Benchmarking, Multi-Split Lesion-Grouped Cross-Validation, and Hardware Profiling:** Under identical partitions, Sparse Focal Loss ($\gamma=2.0$), uniform class sampling ($1/7$), and multiple random seeds ($\{42, 100, 2024\}$), fusing the 2,240-parameter ABCD tabular branch with EfficientNetV2B0 boosts Macro Recall by $+5.34$ percentage points ($55.1\% \pm 1.3\% \to 60.5\% \pm 2.7\%$, Multiclass Accuracy $69.8\% \pm 2.0\%$, Macro ROC-AUC $0.927 \pm 0.004$), outperforming the $4.6\times$ larger **ConvNeXt-Tiny** ($27.92\text{M}$ parameters) while training $5.3\times$ faster per epoch ($23.6\text{ s}$ vs. $124.8\text{ s}$), and coming within $1.2$ p.p. of the $3.9\times$ larger **ResNet50** baseline ($71.0\% \pm 2.2\%$ accuracy). Repeating the evaluation across **5 disjoint lesion-grouped 70/15/15 splits** ($S_1\dots S_5$, $\sim 825$ unique test lesions per split) and **10 independent random seeds** ($\mathcal{S}_{10}$) confirms consistent hybrid gains across every partition ($61.4\% \pm 2.9\%$ vs. $58.9\% \pm 4.4\%$ Macro Recall across 5 splits, reducing inter-split variance by $33.8\%$; $83.5\% \pm 5.9\%$ threshold-optimized Melanoma Recall across 5 splits; and $64.9\% \pm 1.7\%$ Macro Recall, $0.925 \pm 0.003$ ROC-AUC, and $80.7\% \pm 4.1\%$ threshold-optimized Melanoma Recall across 10 seeds, $p = 4.26 \times 10^{-8}$).
4. **Probabilistic Calibration, High-Sensitivity Melanoma Threshold Tuning, Perturbation Robustness, and Multi-Center External Validation:** We explicitly distinguish probabilistic calibration—where validation-fitted Temperature Scaling ($T=0.82$) reduces Expected Calibration Error from 6.55% (Brier Score 0.4161) to **3.26% (Brier Score 0.4114)**—from validation-tuned per-class decision thresholds ($\theta_k$), which elevate **Melanoma Recall from $47.6\% \pm 5.3\%$ to $84.3\% \pm 2.8\%$ across seeds ($86.1\%$ on the primary seed, $205/238$ melanomas detected, $\text{NPV} = 97.4\%$)** and retain $78.6\text{--}94.1\%$ melanoma sensitivity across seven photometric and acquisition perturbations, complemented by Grad-CAM visual explanations. Furthermore, zero-shot multi-center external validation on $N_{\text{ext}} = 2,546$ independent dermoscopic images from **Hospital Clínic de Barcelona (`BCN20000`, $N=2,382$)** and **Memorial Sloan Kettering Cancer Center (`MSK`, $N=164$)** (`flwrlabs/fed-isic2019`, excluding all HAM10000 centers) confirms that multimodal ABCD fusion boosts external multiclass accuracy by $+5.4$ p.p. ($35.3\% \to 40.7\%$) and uncalibrated melanoma recall by $+21.2$ p.p. ($31.1\% \to 52.3\%$), while transferring the HAM10000 validation thresholds ($\boldsymbol{\theta}^*$) achieves **$82.0\%$ external Melanoma Recall ($86.2\%$ on `BCN20000`)** and safely routes **$86.1\%$ ($87/101$) of unseen out-of-taxonomy Squamous Cell Carcinomas (`SCC`)** into biopsy referral categories.

### Alignment with the Scope of *Biomedical Signal Processing and Control*
This work directly addresses the core scope of *BSPC* by integrating classical biomedical image processing (morphological filtering, Telea inpainting, co-occurrence texture analysis, invariant moments) with compact multimodal deep learning and rigorous clinical decision theory for non-invasive dermatological diagnosis.

### Declarations
This manuscript is original, has not been published previously, and is not under consideration for publication elsewhere. The authors declare no competing financial or personal interests. All data and reproducible source code (`eda_pca_skincancer.ipynb`) are publicly accessible.

Thank you for your time and consideration of our manuscript. We look forward to hearing from you.

Sincerely,

**Alexandre Ramos da Silva**  
**Prof. Dr. Everton Gomede (PhD)**  
Postgraduate Program in Data Science and Artificial Intelligence Applied to Healthcare  
GitHub Repository: https://github.com/aramos197442/skin_cancer
