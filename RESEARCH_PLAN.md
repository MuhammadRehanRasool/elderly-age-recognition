# Research Plan — DL Assignment 04 (due 15 Dec 2026)

**Working paper title:**
*"Who Counts as Old? Accurate, Robust and Reliable Elderly (60+) Recognition from Facial Images in Real Time"*

---

## 1. The core idea (one paragraph)

Most age-estimation work optimises overall MAE. But real applications (priority service, assistive
systems, healthcare kiosks) care about one decision: **is this person 60+?** Elderly faces are rare in
datasets (~11% of UTKFace), get the highest error, and degrade most under bad lighting / pose.
We build a real-time system and study the 60+ decision along three axes:
**accuracy** (which backbone/loss), **robustness** (corrupted images, per age group), and
**reliability** (calibrated confidence + "I'm not sure" abstention).

## 2. Three contributions (for the paper)

1. **Elderly-focused evaluation** — one model predicts a full age distribution (0–100); exact age and
   age group both come from it. Compare backbones + imbalance handling, reporting 60+ Precision/Recall/F1,
   per-age-group MAE, and fairness (60+ recall by gender & race).
2. **UTKFace-C robustness benchmark** — test-time corruptions (brightness/dark, gamma, blur, noise, JPEG,
   synthetic mask/sunglasses, rotation) × 5 severities, broken down **per age group**. No such
   age-group-wise benchmark was found in literature.
3. **Reliable confidence** — temperature scaling (ECE before/after) + split-conformal age intervals →
   3-way decision: *Elderly / Not elderly / Uncertain*. Measure coverage on clean and corrupted data.

## 3. Key research finding that shapes the design

Paplham & Franc (CVPR 2024): with fair comparison, fancy age losses ≈ plain cross-entropy.
What matters: **backbone + pretraining, input resolution, face crop covering whole head**.
Best: FaRL ViT-B/16 (frozen) + MLP → UTKFace MAE **3.87**. Use their **published splits** so numbers
are comparable to the literature.

## 4. Method

### Pipeline
```
Frame → Face detector (RetinaFace main, YuNet/MTCNN comparison) → 5 landmarks → align + 30% margin → 224×224
      → Backbone → 101-way softmax p(k), k=0..100
      → age  = Σ k·p(k)                       (for MAE)
      → P(group g) = Σ_{k∈g} p(k)             (Child <18, Young 18–39, Middle 40–59, Elderly 60+)
      → temperature-scaled confidence, EMA over frames per tracked face
      → red box + "ELDERLY 87%" if Elderly
```

### Models to compare (same split, same preprocessing)
| ID | Backbone | Training | Why |
|---|---|---|---|
| M1 | MobileNetV3-L / EfficientNet-B0 | fine-tune | real-time / edge |
| M2 | ConvNeXt-Tiny (or ResNet-50) | fine-tune | strong CNN (assignment says CNN) |
| M3 | FaRL ViT-B/16 | **frozen** features + MLP | SOTA reference only — it is a ViT, NOT a CNN, so it is never the main model |

**Main (submitted) model must be a CNN (M2 or M1)** — the assignment explicitly asks for a CNN.
M3 is only a comparison row + evidence for the "attention mechanisms" improvement discussion.

### Face detector
**RetinaFace = official detector** (assignment names MTCNN / RetinaFace; use `batch-face` mobilenet0.25 on GPU).
YuNet / MTCNN only appear in the detector speed comparison (E9).

### RNN (rubric criterion 3 says "CNN and RNN")
No RNN is required by the task itself. Cover it by: (a) theory section — role of RNN/LSTM for
temporal modelling of video; (b) Alg. 3 temporal smoothing (EMA) framed as a lightweight recurrent
filter, with a note that a GRU over per-track sequences is future work. **Ask Dr. Siddique whether an RNN is expected.**

### Loss
Cross-entropy over 101 ages (DEX style). Ablation on best CNN: + square-root-inverse class weights
(or LDS, Yang et al. ICML 2021) → does elderly recall improve?

## 5. Experiments (priority order — cut from the bottom if short on time)

| # | Experiment | Output |
|---|---|---|
| E1 | ★ Train M1, M2 (M3 if time) | MAE, CS@5, 4-class Acc/P/R/F1, confusion matrix, FPS |
| E2 | ★ Real-time webcam demo | recorded video/GIF + screenshots, FPS table |
| E3 | ★ Robustness UTKFace-C | MAE & 60+ recall vs severity, per age group (line plots) |
| E4 | ★ Calibration | ECE + reliability diagram before/after temperature scaling |
| E5 | Imbalance ablation | elderly recall with/without class weights |
| E6 | Grad-CAM + error analysis | heatmaps; misclassifications around the 55–65 boundary |
| E7 | Fairness | 60+ recall by gender & race |
| E8 | Conformal intervals + abstain | coverage, abstention-rate vs recall |
| E9 | Detector comparison | YuNet vs RetinaFace vs MTCNN FPS & misses |
| E10 | ★ Unseen real images | 10–20 photos NOT from UTKFace (incl. group photos, elderly people) → annotated outputs |
| E11 | ★ Multi-face live video | demo frame/video with ≥2 faces at once, one elderly highlighted |
| E12 | ★ Expression & real pose | webcam/photos: neutral vs smiling, frontal vs side-turned (yaw) → how prediction changes |

Note: E3 rotation only simulates in-plane tilt (roll), not real head-turn (yaw) — E12 covers that.

★ = must have for the assignment. Rest = makes it stand out / paper material.
**After submission (paper extension):** 5 splits mean±std, cross-dataset test on AgeDB & FairFace,
65+ sensitivity check, significance tests.

## 6. Three-day schedule

- **Day 1 (13 Dec):** env setup; download UTKFace (aligned/cropped, Kaggle `jangedoo/utkface-new`);
  EDA (age histogram, count 60+ from filenames, race/gender); dataloader with Paplham splits;
  train M1 on Colab. Start M2 overnight.
- **Day 2 (14 Dec):** evaluate (E1), temperature scaling (E4), Grad-CAM (E6), M3 frozen-FaRL if time;
  build `realtime.py` (YuNet + tracking + EMA) and record demo (E2).
- **Day 3 (15 Dec):** UTKFace-C (E3) + fairness (E7); write IEEE report + algorithms in notebook;
  export `.ipynb`, `.html` (`nbconvert --to html`), `.pdf` (`--to webpdf`).

## 7. Notebook / IEEE report structure

Abstract · I. Introduction (problem, why elderly, contributions) · II. Related Work · III. Theoretical
Background (CV & face detection, CNNs, age estimation, confidence/softmax/calibration, real-time) ·
IV. Methodology (pipeline, **Algorithms 1–3 with notation**, assumptions) · V. Experimental Setup
(dataset, splits, hyperparameters, hardware) · VI. Results · VII. Discussion (lighting/expression/pose,
real-time challenges, misclassification, improvements: attention, lighter nets, quantisation) ·
VIII. Conclusion · GenAI Usage Statement · References.

### Algorithms to write (rubric criterion 3)
- **Alg. 1** Training: dataset 𝒟={(xᵢ,yᵢ)}, f_θ, p=softmax(f_θ(x)), ℒ=−log p_{yᵢ}(+weights w_{yᵢ}), AdamW.
- **Alg. 2** Inference: ŷ=Σ k·p_k, P(g)=Σ_{k∈g} p_k, ĝ=argmax, conf=softmax(z/T).
- **Alg. 3** Real-time loop: detect → align → batch → predict → EMA p̄ₜ=αp̄ₜ₋₁+(1−α)pₜ → draw.

### Metrics (formulas in report)
MAE = (1/N)Σ|ŷᵢ−yᵢ| · CS@5 · Accuracy · macro P/R/F1 · ECE · FPS.

### Stated assumptions
Elderly = 60+ (WHO); UTKFace labels are partly estimated (noise); UTKFace has no identity labels so
subject-exclusive split not guaranteed; faces < 40 px ignored; frontal-ish faces.

## 8. Tools
Python 3.11/3.12, `torch` (CUDA), `timm`, `opencv-python` (YuNet: `cv2.FaceDetectorYN`),
`batch-face` or `retina-face` (RetinaFace), `grad-cam`, `torchmetrics`, `imagecorruptions`,
`scikit-learn`, `matplotlib`, `imageio`. Avoid `insightface` on Windows.
Webcam: run as separate `realtime.py` (cv2.imshow crashes inside Jupyter on Windows).
**Pitfall:** preprocessing at train time and webcam time must be identical.

## 9. Key references (VERIFY each before citing)
- J. Paplhám, V. Franc, "A Call to Reflect on Evaluation Practices for Age Estimation," CVPR 2024. arXiv:2307.04570 · github.com/paplhjak/Facial-Age-Estimation-Benchmark
- Y. Zheng et al., "General Facial Representation Learning in a Visual-Linguistic Manner" (FaRL), CVPR 2022.
- R. Rothe, R. Timofte, L. Van Gool, "DEX," ICCVW 2015 / IJCV 2018.
- Z. Zhang, Y. Song, H. Qi, "Age Progression/Regression by Conditional Adversarial Autoencoder" (UTKFace), CVPR 2017.
- W. Cao, V. Mirjalili, S. Raschka, "CORAL," Pattern Recognit. Lett., 2020.
- Y. Yang et al., "Delving into Deep Imbalanced Regression," ICML 2021.
- C. Guo et al., "On Calibration of Modern Neural Networks," ICML 2017.
- M. Kuprashevich, I. Tolstykh, "MiVOLO," arXiv:2307.04616, 2023.
- T.-Y. Yang et al., "SSR-Net," IJCAI 2018. · C3AE, CVPR 2019 (arXiv:1904.05059).
- K. Zhang et al., "MTCNN," IEEE SPL 2016. · J. Deng et al., "RetinaFace," CVPR 2020.
- R. R. Selvaraju et al., "Grad-CAM," ICCV 2017.
- K. Kärkkäinen, J. Joo, "FairFace," WACV 2021.
- S. Puc et al., "Analysis of Race and Gender Bias in Deep Age Estimation Models," EUSIPCO 2020.
- T. Ganel et al., "Biases in human perception of facial age ... in current AI technology," Sci. Rep. 2022.
- J. J. Park et al., "Understanding the Representation and Representativeness of Age in AI Data Sets," AIES 2021.
- D. Hendrycks, T. Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions," ICLR 2019.
- WHO, "Ageing and health" (60+ definition).

## 10. Venues (for the paper later)
ICSIP 2027 (deadline ~5 Feb 2027) · IJCB 2027 (~Apr 2027, unconfirmed) · ICIP 2027 · CVPR 2027
workshops · IEEE regional (INMIC, TENCON) · arXiv anytime. Discuss authorship with Dr. Tariq Siddique.
