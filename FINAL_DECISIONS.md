# Final Design Decisions (after 3-way debate) — DL Assignment 04

Debaters: **A** = Accuracy first · **B** = Real-time first · **C** = Rubric/marks first.

## Unanimous (all 3 agreed → no debate needed)
| Decision | Why |
|---|---|
| Dataset: **UTKFace** (Kaggle `jangedoo/utkface-new`), stratified 70/15/15 split, fixed seed | Exact ages 0–116, includes elderly, small enough for 3 days. Assumption: no identity labels → split not subject-exclusive. |
| Output head: **DEX — 101-way softmax (ages 0–100), cross-entropy** | One head gives MAE (ŷ=Σk·p_k), group confidence (P(G)=Σ_{k∈G}p_k) and Acc/P/R/F1. Paplham & Franc (CVPR 2024): plain CE ≈ specialised age losses. |
| ImageNet-pretrained backbone, fine-tuned | Scratch costs ~0.6–1 MAE (5.32 vs 4.75). |
| Imbalance: class-balanced sampler + **elderly threshold τ tuned on validation for high recall** | 60+ ≈ 11% of data; missing an elderly person is the costly error. Report the precision–recall trade-off. |
| Same crop margin (~25%) at training and webcam time | #1 cause of "great test score, bad live demo". |
| Webcam app as separate `app.py`; notebook processes a recorded video for embedded outputs | `cv2.imshow` can hang inside Jupyter on Windows; Colab has no webcam. |
| Face tracking (IoU) + temporal smoothing | Stops label flicker; multiple faces get stable IDs. |

## Disputed → Verdict
| Topic | A | B | C | **Verdict & reason** |
|---|---|---|---|---|
| Detector | RetinaFace-R50 | YuNet | RetinaFace-MobileNet | **RetinaFace (`batch-face`), backbone as a flag: ResNet50 on GPU, MobileNet0.25 on CPU.** Named in the brief (no justification needed), best Hard AP, gives landmarks. YuNet & MTCNN only in a measured FPS comparison table. |
| Main age CNN | ResNet-50 | EfficientNet-B0 | ResNet-50 | **ResNet-50 @224px.** Only CNN with verified UTKFace numbers (4.38–4.75), 2/3 votes, residual block easy to write in notation, easy Grad-CAM. EfficientNet-B0 = optional 3rd row if CPU demo is too slow. |
| Custom CNN | ablation only | no | yes (AgeNet-S) | **Yes, small custom CNN as baseline.** ~20 min training; gives the "Algorithm Design" exhibit + a comparison table (scratch vs pretrained). |
| Input size | 224 | 160 | 224 | **224.** Resolution matters (128px→4.81, 256px→4.38). |
| RNN | EMA as recurrence | EMA as recurrence | small GRU on synthetic sequences | **EMA smoothing written as a recurrence h_t=αx_t+(1−α)h_{t−1} + full RNN/GRU theory with equations. Ask the instructor; build GRU only if required** — synthetic-sequence training is a weak, contrived experiment. |
| Ensemble / TTA | ensemble + flip TTA | no | no | **Flip-TTA for test evaluation only** (nearly free). No ensemble. |
| ONNX export | – | yes | no | **No** (extra failure mode). Mention as an improvement in Discussion. |
| Age groups | 0–17/18–39/40–59/60+ | 0–12/13–35/36–59/60+ | 0–12/13–30/31–59/60+ | **Child 0–17, Young Adult 18–39, Middle-Aged 40–59, Elderly 60+** — 18 = legal adulthood, 60 = WHO definition, clean 20-year bands → easiest to justify. |
| Lighting/pose/expression | augment | augment | perturbation tests | **Both:** augmentation in training + a measured perturbation table (brightness/gamma, blur, rotation) + webcam examples for expression and head-turn. |

## Final stack
RetinaFace → 25% margin crop → 224×224, ImageNet normalisation → ResNet-50 (DEX 101) →
ŷ, P(G), argmax G, P(Elderly) ≥ τ → IoU tracking + EMA → red box "ELDERLY 87%", FPS counter.
Models compared: Custom CNN (baseline) vs ResNet-50 (main) [vs EfficientNet-B0 optional].
Training: AdamW (backbone 1e-4, head 1e-3), cosine, 15–20 epochs, AMP, batch 64, 2 warm-up epochs with frozen backbone; aug: flip, ±15° rotation, colour/brightness jitter, blur, mild random-resized-crop.

## Build order (each later item droppable)
1. Data + EDA → 2. ResNet-50 DEX training + metrics → 3. Real-time app → 4. Report + algorithms/notation
→ 5. Custom CNN baseline → 6. Perturbation table + Grad-CAM → 7. (GRU only if instructor requires).

## Notation blocks for the report (from C)
Convolution Y=σ(W∗X+b) · BatchNorm/ReLU · residual y=F(x,{W_i})+x · softmax & DEX ŷ=Σk·p_k ·
CE loss · group aggregation P(G) · EMA recurrence (+ RNN/GRU equations in theory) · detector anchors &
multi-task loss · metrics (MAE, P, R, F1 macro) · Algorithms 1–3 (train, infer, video loop) · one symbol table.
