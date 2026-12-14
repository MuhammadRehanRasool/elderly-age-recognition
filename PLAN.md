# MASTER PLAN — DL Assignment 04: Real-Time Elderly Recognition (Facial Age Estimation)

> **Start of a new Claude session:** read this whole file first. The student writes the code
> themselves; Claude explains concepts, reviews code and helps debug — it does NOT write full
> solutions unless asked. Every help Claude gives must be logged in §12 (GenAI statement).
> Scope = **only what the assignment asks**. No research-paper extras.

- **Course:** DSC-707 Deep Learning — Dr. Muhammad Tariq Siddique — Bahria University (Karachi), MSAI
- **Due:** **15 Dec 2026** · Marks: 20 · Individual
- **Deliverables:** `.ipynb` + `.html` + `.pdf` — IEEE-format report written *inside* the notebook (Markdown)
- **Hardware:** NVIDIA **RTX 3060 12 GB** (train locally) · Windows 11 · Python 3.11 (installed at
  `C:\Users\muham\AppData\Local\Programs\Python\Python311\python.exe`)

---

## 1. What the assignment wants (checklist — every box must be visible in the notebook)

**Theory**
- [ ] Basics of computer vision & face detection
- [ ] CNN fundamentals for facial feature extraction
- [ ] Facial age estimation & age-group classification
- [ ] Role of deep learning in real-time image/video processing
- [ ] Prediction confidence & classification

**Implementation**
- [ ] Pre-trained face detector (assignment names MTCNN / RetinaFace) → **RetinaFace**
- [ ] CNN age model (architecture or pre-trained) → **ResNet-50 (main) + custom CNN (baseline)**
- [ ] Age groups defined (Child / Young Adult / Middle-Aged / Elderly)
- [ ] Elderly identified from predicted group
- [ ] Capture webcam/video → detect & extract faces → preprocess (resize, normalise) → CNN features →
      predict age & group → compute & display confidence → highlight elderly (box + label)

**Experimentation**
- [ ] Train/fine-tune on UTKFace
- [ ] Test on **unseen images** (test split + my own external photos) and **live video**
- [ ] Sample results: faces + age group + confidence %
- [ ] Metrics: **Accuracy, Precision, Recall, F1, MAE**
- [ ] Discuss: performance · lighting / expression / viewing angle · real-time challenges ·
      misclassification across groups · improvements (attention, better CNNs, real-time optimisation)

**Expected output:** working real-time app, **multiple faces**, age group + confidence, elderly highlighted.

**Rules:** state GenAI usage exactly · IEEE format · submit ipynb + html + pdf.

### Rubric (5 criteria × Excellent 16–20) → how we hit "Excellent"
| Criterion | What earns Excellent | Where in notebook |
|---|---|---|
| 1. Understanding the problem | Clear problem + *underlying issues* (age is continuous & subjective, ageing differs per person, elderly under-represented ≈11%, lighting/pose/expression, real-time constraint, label noise) | §I Introduction, §II Problem Analysis |
| 2. Research | All info needed: theory + related work + justified choices with citations | §III Theory, §IV Related Work, §V Design Justification |
| 3. CNN & RNN Algorithm Design | **Algorithms with complete notation** + symbol table; RNN covered via theory + temporal recurrence | §VI Methodology (Algorithms 1–4) |
| 4. Code | Complete, follows the algorithms, **clear assumptions** cell | §VII Implementation |
| 5. Report | Clean IEEE structure, figures with captions, tables, references | Whole notebook |

---

## 2. Final design decisions (+ WHY — reuse this text in §V of the report)

Chosen after a 3-way comparison (accuracy-first vs real-time-first vs rubric-first).

| Component | Choice | Why |
|---|---|---|
| Face detector | **RetinaFace (ResNet-50 backbone)** via `batch-face`, on GPU | Named in the assignment; best accuracy on hard faces (WIDER FACE Hard AP 89.6 vs MTCNN 60.7, YuNet 76.8); returns 5 landmarks; real-time on GPU. MobileNet-0.25 backbone available as a faster flag. |
| Detector comparison | RetinaFace-R50 vs RetinaFace-MobileNet vs YuNet (OpenCV) — **measured FPS on my laptop** | Justifies the choice with my own numbers. (MTCNN optional — `facenet-pytorch` pins old torch; install only in a separate venv if wanted.) |
| Dataset | **UTKFace** aligned & cropped (Kaggle `jangedoo/utkface-new`), ~23.7k images, ages 0–116 | Exact age labels → enables MAE; contains elderly; small enough for 2 days. IMDB-WIKI too big/noisy; Adience/FairFace have only age bins (no MAE). |
| Split | Stratified **70 / 15 / 15** (train/val/test) by age group, `seed=42` | Keeps group proportions equal in all splits. Test set touched only once at the end. |
| Main age model | **ResNet-50, ImageNet-pretrained, fine-tuned, 224×224 input** | Verified UTKFace MAE ≈ 4.4–4.8 in literature (Paplham & Franc, CVPR 2024); residual block is easy to express in notation; easy Grad-CAM. |
| Baseline model | **Small custom CNN from scratch** (4 conv blocks), same head | Shows own architecture design + "scratch vs transfer learning" comparison table. |
| Output head | **DEX: 101-way softmax over ages 0–100, cross-entropy loss** | ONE model gives everything: age ŷ = Σ k·p_k (→ MAE), group probability P(G)=Σ_{k∈G} p_k (→ confidence %), group = argmax (→ Acc/P/R/F1). Plain CE ≈ specialised age losses (Paplham & Franc 2024). 4-class head can't give MAE; regression gives no natural confidence. |
| Age groups | **Child 0–17 · Young Adult 18–39 · Middle-Aged 40–59 · Elderly 60+** | 18 = legal adulthood; 60 = WHO definition of older people; clean 20-year bands. |
| Elderly decision | Elderly if **P(Elderly) ≥ τ**, τ tuned on validation set for high recall (default 0.5 if no time) | Missing an elderly person is the costly error; the elderly class is only ~11% of data. |
| Class imbalance | `WeightedRandomSampler` (inverse group frequency) | Prevents the model ignoring the rare elderly class. |
| Input size | 224×224, ImageNet mean/std normalisation | Resolution strongly affects MAE (64px→5.83, 128px→4.81, 256px→4.38). |
| Augmentation | horizontal flip, rotation ±15°, ColorJitter (brightness/contrast 0.3), slight Gaussian blur, RandomResizedCrop(scale 0.85–1) | Simulates webcam lighting/pose; maps directly to the "lighting & angle" discussion. |
| Test-time | Flip-TTA (average original + mirrored prediction) for test metrics | Nearly free small accuracy gain. |
| Real-time | Separate `app.py` (OpenCV window), IoU face tracking, **EMA smoothing** of probabilities per face, FPS counter | `cv2.imshow` can hang inside Jupyter on Windows; smoothing stops label flicker. |
| "RNN" in rubric | Full RNN/LSTM/GRU theory with equations + EMA smoothing formalised as a first-order recurrence h_t = α·p_t + (1−α)·h_{t−1}. **Stretch (only if time left on Day 3):** tiny GRU over per-face probability sequences. | Covers the rubric wording without a contrived experiment. |
| NOT doing | Ensembles, ONNX/TensorRT, IMDB-WIKI pretraining, ViTs | Extra risk/time; mention as future improvements. |

---

## 3. Environment setup (Day 1, first 30 min)

```powershell
cd D:\PROGRAMMING\university\masters\dl-assignment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# PyTorch with CUDA — copy the exact command for the latest CUDA 12.x wheel from https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install timm opencv-python batch-face scikit-learn pandas matplotlib seaborn tqdm grad-cam imageio jupyterlab ipykernel kaggle "nbconvert[webpdf]"
python -m ipykernel install --user --name dl-a4 --display-name "DL-A4 (py3.11)"
playwright install chromium        # needed by nbconvert webpdf
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
✅ Checkpoint: last line prints `True` and `RTX 3060`.

**Dataset download:** Kaggle → `jangedoo/utkface-new` (≈171 MB) → extract to `data/utkface/`
(either via website or `kaggle datasets download -d jangedoo/utkface-new -p data --unzip` after putting
`kaggle.json` in `C:\Users\muham\.kaggle\`). Use the **`UTKFace/`** folder (aligned & cropped, 200×200).

**YuNet model (for detector comparison):** download `face_detection_yunet_2023mar.onnx` from
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet → `models/`.

---

## 4. Project structure

```
dl-assignment/
├── PLAN.md                     ← this file
├── Assignment04_Report.ipynb   ← THE deliverable (IEEE report + code + results)
├── src/
│   ├── config.py               ← paths, age groups, seed, hyperparameters
│   ├── data.py                 ← filename parsing, split, Dataset class, transforms
│   ├── models.py               ← CustomCNN, build_resnet50(), DEX head helpers
│   ├── train.py                ← training loop (runnable as script)
│   ├── metrics.py              ← MAE, group metrics, confusion matrix, threshold tuning
│   ├── detector.py             ← RetinaFace / YuNet wrappers, crop_with_margin()
│   ├── pipeline.py             ← predict_faces(frame) = detect → crop → model → outputs
│   └── tracker.py              ← IoU tracker + EMA smoothing
├── app.py                      ← live webcam app (also --video input, --save output)
├── data/utkface/UTKFace/*.jpg
├── data/external/              ← my own unseen test photos (10–20, incl. group & elderly)
├── models/                     ← saved weights (.pt), yunet .onnx
└── outputs/                    ← figures, demo.mp4, demo.gif, annotated images, results.csv
```
**Windows pitfall:** with `DataLoader(num_workers>0)` the Dataset class MUST live in a `.py` file
(`src/data.py`), not inside a notebook cell, and scripts need `if __name__ == "__main__":`.
Tip: pre-resize all images to 224 once and cache → training becomes much faster.

---

## 5. Day-by-day plan (today = 13 Dec, due 15 Dec)

### DAY 1 — 13 Dec: data + models trained
| # | Task | Concepts to understand first | Done when |
|---|---|---|---|
| 1.1 | Env setup (§3) | venv, CUDA | GPU visible in torch |
| 1.2 | Parse filenames `age_gender_race_datetime.jpg.chip.jpg`; skip malformed names; clip age to 0–100 | label noise | DataFrame with path/age/gender/race |
| 1.3 | EDA: age histogram, group counts (bar chart), gender/race counts, 4×4 sample grid per group | class imbalance | 3 figures saved to `outputs/` |
| 1.4 | Stratified 70/15/15 split, save to CSV | stratification, data leakage | `splits.csv` |
| 1.5 | Dataset + transforms (train aug vs eval) | normalisation, augmentation | one batch visualised correctly |
| 1.6 | Custom CNN + DEX head; train ~15 epochs | conv, pooling, BN, softmax, CE, expected value | val MAE logged |
| 1.7 | ResNet-50 fine-tune (2 epochs frozen backbone → unfreeze; AdamW backbone 1e-4 / head 1e-3; cosine; AMP; batch 64; 15–20 epochs; save best by **val MAE**) | transfer learning, LR schedule, mixed precision | `models/resnet50_best.pt`, loss/MAE curves |

Expected: ResNet-50 ≈ 30–60 min on RTX 3060; custom CNN ≈ 10–20 min. Start ResNet-50 training, then
work on 1.6 code-reading / Day-2 prep while it runs.

### DAY 2 — 14 Dec: evaluation + real-time app
| # | Task | Done when |
|---|---|---|
| 2.1 | Test-set evaluation for both models (+flip-TTA): MAE, Accuracy, macro & per-class P/R/F1, confusion matrix, per-group MAE | results table + confusion matrix figure |
| 2.2 | Elderly threshold τ: precision–recall curve for Elderly on **val**, pick τ, report test Elderly P/R/F1 | PR-curve figure |
| 2.3 | Error analysis: grid of worst predictions; which groups get confused (expect 40–59 ↔ 60+, 18–39 ↔ 40–59) | misclassification figure |
| 2.4 | Grad-CAM on ResNet-50 (layer4) for 1–2 correct + 1 wrong example per group | Grad-CAM figure |
| 2.5 | `detector.py`: RetinaFace wrapper → boxes, scores, landmarks; `crop_with_margin()` — **tune margin (~25%) so webcam crops look like UTKFace crops** (compare side by side!) | crop comparison figure |
| 2.6 | `pipeline.py` + `tracker.py` (IoU match, EMA α≈0.6 on old state) | works on a still group photo |
| 2.7 | `app.py`: webcam loop, multiple faces, green box normal / **red box + "ELDERLY 87%"**, label "Young Adult 72% (~27y)", FPS counter, `--video` & `--save` flags, `q` to quit | live demo runs |
| 2.8 | Record demo: webcam (me + others / phone screen showing elderly photos / a YouTube clip of elderly people) → `outputs/demo.mp4` + GIF + 3–4 screenshots | files saved |
| 2.9 | Unseen external photos (10–20, group photos, elderly relatives with permission) → annotated grid | figure |

### DAY 3 — 15 Dec: robustness + report + submit
| # | Task | Done when |
|---|---|---|
| 3.1 | Robustness table on test set: brightness ×0.4/×0.7/×1.3, gamma, Gaussian blur σ=1/2, rotation 15°/30° → MAE & accuracy & Elderly recall per condition | table + line plot |
| 3.2 | Expression & viewing-angle: webcam/photos neutral vs smiling, frontal vs turned head → screenshots + short observations | figure |
| 3.3 | Detector FPS comparison (RetinaFace-R50 / RetinaFace-MobileNet / YuNet) + full pipeline FPS (1 face vs 3+ faces) | FPS table |
| 3.4 | Write all report sections (§6), algorithms (§7), assumptions (§9), GenAI statement (§12), references (§11) | notebook complete |
| 3.5 | (Stretch only) tiny GRU temporal model | — |
| 3.6 | Restart kernel → Run All → export html + pdf (§13) | 3 files ready |

**If running out of time, drop in this order:** 3.5 → 3.3 (keep only pipeline FPS) → 2.4 → custom CNN epochs (cut to 8) → 3.2 (keep 2 screenshots). Never drop: metrics, live demo, algorithms, discussion.

---

## 6. Notebook = IEEE report structure

Title block: title, author, student ID, course, instructor, date.
1. **Abstract** (150–200 words: problem, method, dataset, key numbers e.g. MAE, accuracy, elderly F1, FPS)
2. **Index Terms** (age estimation, CNN, RetinaFace, ResNet-50, real-time, elderly recognition)
3. **I. Introduction** — motivation (ageing population, priority services, healthcare/assistive), objective, contributions list
4. **II. Problem Statement & Analysis** — formal definition; underlying issues: subjective/continuous age, individual ageing variation, imbalance (11% elderly), label noise in UTKFace, lighting/pose/expression/occlusion, real-time latency, group boundaries (59 vs 60)
5. **III. Theoretical Background**
   - A. Computer vision & face detection (sliding window → Viola-Jones → CNN detectors; anchors, IoU, NMS; MTCNN vs RetinaFace)
   - B. CNNs (convolution, ReLU, pooling, BatchNorm, receptive field, residual learning, transfer learning)
   - C. Facial age estimation (regression vs classification vs DEX expected value; age groups)
   - D. Deep learning for real-time video (frame pipeline, latency/FPS, GPU, batching, tracking)
   - E. **RNNs** (RNN, LSTM, GRU equations; why temporal modelling helps video; link to our EMA recurrence)
   - F. Prediction confidence (softmax probabilities, group probability, thresholding, calibration idea)
6. **IV. Related Work** — DEX, SSR-Net, C3AE, CORAL, MiVOLO, Paplham & Franc 2024; MTCNN, RetinaFace; small comparison table
7. **V. Design Choices & Justification** — table from §2 of this plan
8. **VI. Methodology** — system diagram, preprocessing, models (architecture tables), **Algorithms 1–4 + symbol table (§7)**, metrics formulas (§8)
9. **VII. Implementation** — Assumptions cell (§9), environment, code (imports from `src/`), hyperparameter table
10. **VIII. Experiments & Results** — dataset/EDA figs, training curves, results table (custom vs ResNet-50), confusion matrix, per-group metrics, Elderly PR curve, sample predictions, external photos, Grad-CAM, robustness table, FPS table, demo screenshots/GIF
11. **IX. Discussion** — performance; lighting/expression/angle; real-time challenges; misclassification; improvements (attention/SE/CBAM, ViT/FaRL, larger & balanced data, IMDB-WIKI pretraining, model compression/ONNX/TensorRT/INT8, GRU temporal model, calibration)
12. **X. Conclusion**
13. **GenAI Usage Statement** (§12)
14. **References** (IEEE numbered, §11)

Every figure: numbered caption ("Fig. 3. Confusion matrix of ResNet-50 on the test set.") and referenced in text.

---

## 7. Algorithms & notation (criterion 3 — write these in Markdown/LaTeX)

**Symbol table:** 𝒟={(x_i, a_i)}_{i=1}^N dataset; x_i ∈ ℝ^{3×224×224} face image; a_i ∈ {0,…,100} true age;
K=101 age classes; f_θ CNN with parameters θ; z ∈ ℝ^K logits; p_k softmax probability of age k;
â predicted age; 𝒢={C, Y, M, E} groups with age sets A_C={0..17}, A_Y={18..39}, A_M={40..59}, A_E={60..100};
P(g) group probability; ĝ predicted group; τ elderly threshold; α EMA factor; h_t^{(j)} smoothed probability of face j at frame t; B batch; η learning rate; λ weight decay.

**Equations:**
- Convolution: Y_{c'}(u,v) = σ( Σ_c Σ_{m,n} W_{c',c}(m,n) · X_c(u+m, v+n) + b_{c'} )
- Residual block: y = ℱ(x, {W_l}) + x
- Softmax: p_k = exp(z_k) / Σ_j exp(z_j)
- Loss (weighted CE): ℒ(θ) = −(1/|B|) Σ_{i∈B} log p_{a_i}(x_i; θ)
- Expected age (DEX): â = Σ_{k=0}^{100} k · p_k
- Group probability: P(g) = Σ_{k∈A_g} p_k ; ĝ = argmax_g P(g) ; confidence = P(ĝ)
- Elderly rule: elderly ⇔ P(E) ≥ τ
- EMA recurrence: h_t = α·h_{t−1} + (1−α)·p_t
- GRU (theory): z_t=σ(W_z x_t+U_z h_{t−1}), r_t=σ(W_r x_t+U_r h_{t−1}), h̃_t=tanh(W x_t+U(r_t⊙h_{t−1})), h_t=(1−z_t)⊙h_{t−1}+z_t⊙h̃_t

**Algorithm 1 – Training:** input 𝒟_train, 𝒟_val, epochs T → init θ (ImageNet) → freeze backbone 2 epochs → for t=1..T: sample balanced batches, augment, forward, ℒ, backprop, AdamW step, cosine LR → evaluate val MAE → keep best θ* → output θ*.
**Algorithm 2 – Age & group inference (one face):** crop → resize 224 → normalise → p=softmax(f_θ*(x)) (+flip TTA) → â, P(g), ĝ, conf, elderly flag.
**Algorithm 3 – Real-time multi-face pipeline:** for each frame: detect faces (RetinaFace) → filter score ≥ 0.9 & size ≥ 40px → crop with margin → batch → Algorithm 2 → match to tracks by IoU → EMA update → draw box (red if elderly) + label + conf → show FPS.
**Algorithm 4 – Evaluation & threshold selection:** predict on val → PR curve for Elderly → choose τ maximising F1 (or recall ≥ 0.85) → apply on test → compute all metrics.

---

## 8. Metrics (formulas in report)
- MAE = (1/N) Σ |â_i − a_i|  (also per group)
- Accuracy = correct groups / N
- Precision_g = TP_g/(TP_g+FP_g), Recall_g = TP_g/(TP_g+FN_g), F1_g = 2PR/(P+R); report **per class + macro average**
- Elderly-vs-rest P/R/F1 at threshold τ
- Confusion matrix (4×4, normalised by row)
- FPS = frames / seconds (pipeline, 1 face and 3+ faces)

Realistic targets: ResNet-50 MAE ≈ 4.5–5.5, group accuracy ≈ 75–85 %, Elderly F1 ≈ 0.75–0.85; custom CNN noticeably worse (that's the point of the comparison). Report honest numbers.

---

## 9. Assumptions (put in a dedicated notebook cell)
1. Elderly = age ≥ 60 (WHO). Groups: 0–17, 18–39, 40–59, 60+.
2. Ages > 100 clipped to 100 (very few samples).
3. UTKFace labels are partly estimated → some label noise.
4. UTKFace has no identity labels → the same person may appear in train and test (split not subject-exclusive).
5. Faces with detector score < 0.9 or smaller than 40×40 px are ignored.
6. Mostly frontal-to-moderate-pose faces; extreme profiles not supported.
7. Webcam crops use the same margin/preprocessing as training crops.
8. Real-time measured on RTX 3060 laptop/desktop at 640×480 webcam resolution.
9. "Real-time" = ≥ 15 FPS.

---

## 10. Concepts to learn along the way (ask Claude to explain each when you reach it)
Transfer learning & fine-tuning · softmax & cross-entropy · DEX expected value · stratified split &
data leakage · class imbalance & weighted sampling · augmentation · AdamW, LR schedules, mixed precision ·
overfitting & early stopping by val MAE · confusion matrix, precision/recall/F1, macro vs weighted ·
PR curve & threshold tuning · anchors/IoU/NMS in detectors · face landmarks & alignment · Grad-CAM ·
EMA smoothing & tracking · RNN/LSTM/GRU equations.

---

## 11. References (IEEE — verify each link before citing)
[1] K. Zhang, Z. Zhang, Z. Li, Y. Qiao, "Joint face detection and alignment using multitask cascaded convolutional networks," *IEEE Signal Process. Lett.*, vol. 23, no. 10, pp. 1499–1503, 2016.
[2] J. Deng, J. Guo, E. Ververas, I. Kotsia, S. Zafeiriou, "RetinaFace: Single-shot multi-level face localisation in the wild," in *Proc. CVPR*, 2020, pp. 5203–5212.
[3] W. Wu, H. Peng, S. Yu, "YuNet: A tiny millisecond-level face detector," *Mach. Intell. Res.*, vol. 20, no. 5, pp. 656–665, 2023.
[4] S. Yang, P. Luo, C. C. Loy, X. Tang, "WIDER FACE: A face detection benchmark," in *Proc. CVPR*, 2016.
[5] P. Viola, M. Jones, "Rapid object detection using a boosted cascade of simple features," in *Proc. CVPR*, 2001.
[6] K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," in *Proc. CVPR*, 2016.
[7] Z. Zhang, Y. Song, H. Qi, "Age progression/regression by conditional adversarial autoencoder," in *Proc. CVPR*, 2017. (UTKFace)
[8] R. Rothe, R. Timofte, L. Van Gool, "Deep expectation of real and apparent age from a single image without facial landmarks," *IJCV*, vol. 126, pp. 144–157, 2018. (DEX)
[9] J. Paplhám, V. Franc, "A call to reflect on evaluation practices for age estimation," in *Proc. CVPR*, 2024. arXiv:2307.04570
[10] T.-Y. Yang et al., "SSR-Net: A compact soft stagewise regression network for age estimation," in *Proc. IJCAI*, 2018.
[11] C. Zhang, S. Liu, X. Xu, C. Zhu, "C3AE: Exploring the limits of compact model for age estimation," in *Proc. CVPR*, 2019.
[12] W. Cao, V. Mirjalili, S. Raschka, "Rank consistent ordinal regression for neural networks with application to age estimation," *Pattern Recognit. Lett.*, vol. 140, 2020.
[13] M. Kuprashevich, I. Tolstykh, "MiVOLO: Multi-input transformer for age and gender estimation," arXiv:2307.04616, 2023.
[14] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. ICCV*, 2017.
[15] J. Deng et al., "ImageNet: A large-scale hierarchical image database," in *Proc. CVPR*, 2009.
[16] I. Loshchilov, F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019. (AdamW)
[17] K. Cho et al., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in *Proc. EMNLP*, 2014. (GRU)
[18] S. Hochreiter, J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, 1997.
[19] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-based learning applied to document recognition," *Proc. IEEE*, 1998.
[20] T. Ganel, C. Sofer, M. A. Goodale, "Biases in human perception of facial age are present and more exaggerated in current AI technology," *Sci. Rep.*, 2022.
[21] World Health Organization, "Ageing and health," fact sheet. https://www.who.int/news-room/fact-sheets/detail/ageing-and-health
[22] J. Hu, L. Shen, G. Sun, "Squeeze-and-excitation networks," in *Proc. CVPR*, 2018. (attention — improvements)

---

## 12. GenAI usage statement (keep updating as you go)
Template:
> Claude (Anthropic, Claude Code) was used for: (1) literature/tool research and comparison of face
> detectors, CNN backbones and datasets; (2) explaining concepts (…list…); (3) planning the project
> structure; (4) debugging the following errors: (…list each error…); (5) reviewing my code for (…).
> All code was written by me; [list any snippet Claude provided, e.g. "the RetinaFace loading snippet in
> detector.py was adapted from Claude's suggestion"]. All results were produced by running my own code.

Log here:
- 12 Dec: research & planning (detector/model/dataset comparison, design decisions).
- 13 Dec: Claude ran the environment setup commands (venv, PyTorch CUDA, package install, kernel registration) and created empty project folders.
- 13 Dec (user asked "proper notebook bana"): Claude WROTE `src/config.py`, `src/data.py` (parsing, stratified split, Dataset, transforms, balanced sampler) and generated `Assignment04_Report.ipynb` — full IEEE skeleton, drafted text for §I, §II, §V, §VI (notation, equations, Algorithms 1–4, metrics), §VII assumptions/hyperparameter table, references, and the EDA/split/augmentation code + figures (VIII-A–C). Must be declared in the GenAI statement (draft already in notebook).
-

---

## 13. Submission checklist
- [ ] Kernel → Restart & Run All succeeds without errors
- [ ] All figures render inline (demo shown as GIF/screenshots, not only an external file)
- [ ] Every checklist item in §1 visibly answered
- [ ] Assumptions cell, GenAI statement, references present
- [ ] `jupyter nbconvert --to html Assignment04_Report.ipynb`
- [ ] `jupyter nbconvert --to webpdf Assignment04_Report.ipynb` (check math & images in PDF)
- [ ] File names: `<RollNo>_<Name>_DL_A4.ipynb / .html / .pdf`
- [ ] Submitted before 15 Dec deadline
