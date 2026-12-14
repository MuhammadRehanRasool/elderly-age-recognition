# Section texts of the report (executed by build_notebook.py). Style follows the approved proposal:
# concrete scenario first, short plain sentences, every claim tied to a number or a source, gap -> problem
# -> questions -> hypotheses, limitations stated openly.  Results placeholders {..} are filled from R below.
import json as _json
_R = _json.loads((ROOT / "outputs" / "report_numbers.json").read_text()) if (ROOT / "outputs" / "report_numbers.json").exists() else {}
def N(key, fmt="{}"):
    return fmt.format(_R[key]) if key in _R else f"[{key}]"

# =====================================================================================  TITLE
md(r"""
<style>
/* wrap long code lines so nothing is cut off in the HTML and PDF versions */
.jp-InputArea-editor pre, .jp-OutputArea-output pre, div.highlight pre { white-space: pre-wrap !important; word-break: break-word; }
</style>
<div align="center">

# Not Missing the Elderly: Real-Time Facial Age Estimation and Elderly Recognition with Deep CNNs

**[Student Name]** — Enrollment No. **[XX-XXXXXX-XXX]**
MS Artificial Intelligence, Department of Computer Science, Bahria University Karachi Campus
DSC-707 Deep Learning — Assignment 04 · Instructor: Dr. Muhammad Tariq Siddique · 15 December 2026

</div>
""")

md(rf"""
**Abstract** — An elderly person waits in a bank queue that offers priority service to senior citizens, but nobody notices. A camera that recognises elderly people could help, but only if it does not miss them, and age estimators are known to underestimate the age of older faces. This study builds a real-time system that detects every face in a video frame with RetinaFace, aligns it to the geometry of the training images, estimates its age with a deep convolutional neural network (CNN) that outputs a probability for every age from 0 to 100, and flags a person as elderly (60+) when the probability mass above 60 exceeds a threshold tuned on validation data. Three CNNs were trained on UTKFace (23,705 images) with an elderly-aware recipe (Gaussian label distributions, an L1 term on the expected age and square-root class balancing): a CNN designed and trained from scratch, ResNet-50 and ConvNeXt-Tiny. The best model, {N('main_name')}, reaches a test mean absolute error (MAE) of {N('main_mae','{:.2f}')} years, a group accuracy of {N('main_acc','{:.1%}')} and an Elderly F1-score of {N('main_eF1','{:.3f}')} (recall {N('main_eR','{:.1%}')}). A gated recurrent unit (GRU) that aggregates the predictions of one tracked face over 16 degraded frames lowers the MAE from {N('t_single','{:.2f}')} (single frame) to {N('t_gru','{:.2f}')} years. The full pipeline runs at {N('fps1','{:.0f}')} frames per second with one face on an RTX 3060.

**Index Terms** — age estimation, elderly recognition, convolutional neural networks, label distribution learning, RetinaFace, gated recurrent unit, real-time video, UTKFace.
""")

# =====================================================================================  I
md(r"""
## I. Introduction

A bank in Karachi offers a priority counter for senior citizens. An elderly man stands in the normal queue because no one has noticed him, and he does not want to ask. Hospitals, airports, pharmacies and public transport face the same problem: help for elderly people exists, but it depends on someone seeing them first. A camera that finds every face in a video and flags the elderly persons in real time can close this gap, but only if it does not miss the people it was built for.

### A. Background
The world is ageing. The World Health Organization (WHO) reports that the number of people aged 60 years and older will grow from 1 billion in 2020 to 1.4 billion by 2030 and to 2.1 billion by 2050; by 2030, one person in six will be 60 or older [21]. WHO uses 60 years as the threshold for "older people", and this study adopts the same definition.

Estimating age from a face is a mature task in computer vision. Deep CNNs learn the visual signs of age (wrinkles, skin texture, the shape of the face) directly from labelled images. DEX [8] treated age as a 101-way classification and used the expected value of the softmax output as the age, and it won the ChaLearn apparent-age challenge in 2015. Paplhám and Franc [9] recently compared many age-estimation methods under one protocol and found that, once the backbone, the data and the face crop are fixed, most specialised losses perform within a few tenths of a year of plain cross-entropy.

### B. Research Gap
Three gaps remain between published age estimators and a system that reliably recognises elderly people.
1. **Old faces are underestimated.** Age estimators shrink their predictions towards the mean age of the training data, so old people look younger to the model. Ganel *et al.* [20] showed that this bias is present in human observers and is *more* pronounced in current AI systems. For a 0–100 regression the bias costs a few years; for a binary "is this person 60+?" decision it turns elderly people into "middle-aged" ones.
2. **The elderly are a minority in the data.** Only 11.3 % of UTKFace images show a person aged 60 or more (Fig. 3). Published results report one overall MAE, which is dominated by young adults, and almost never the MAE, recall or F1-score for the elderly group.
3. **Benchmarks are not webcams.** Test images in benchmarks are cropped and aligned in the same way as the training images. A live camera produces faces with other crops, lighting, blur and resolution, and most papers do not state how their face crop at test time matches the one used in training.

### C. Problem Statement
A real-time camera system must detect several faces per frame, estimate each person's age group with a stated confidence, and highlight the elderly. Standard age estimators trained on imbalanced data underestimate old faces, are scored with metrics that hide the elderly group, and are rarely checked on webcam-like input. **In short, there is no measured way to know how many elderly people such a system misses, and no tested recipe for missing fewer of them.**

### D. Research Questions
- **RQ1 (Model).** How much better is a pretrained deep CNN than a CNN trained from scratch at estimating age and recognising elderly people?
- **RQ2 (Elderly).** Does an elderly decision threshold tuned on validation data reduce the number of missed elderly people compared with the standard arg-max decision?
- **RQ3 (Conditions).** How do lighting, blur, viewing angle, resolution and occlusion affect the predictions, and can a recurrent model over the frames of a face track recover the loss?
- **RQ4 (Real time).** Can the full pipeline (detection, alignment, CNN, tracking) process several faces per frame at 15 frames per second or more?

### E. Objectives and Hypotheses
The objectives are to (i) build the pipeline end to end, (ii) train and compare three CNNs on UTKFace [7], (iii) select the elderly threshold on validation data only, (iv) measure robustness and the benefit of temporal aggregation, and (v) measure the speed of every stage. The hypotheses, tested in Section VIII, are:
- **H1.** Fine-tuned pretrained CNNs reach a lower MAE and a higher Elderly F1-score than the scratch CNN.
- **H2.** A threshold on P(Elderly) tuned on validation data raises Elderly recall and F1 compared with the arg-max decision.
- **H3.** Under webcam-like degradation, aggregating a face track with a GRU or an exponential moving average (EMA) gives a lower MAE than a single frame.

### F. Contributions
1. A complete real-time pipeline: RetinaFace [2] → landmark alignment to a template *measured* on UTKFace → CNN with a 101-way age distribution → age, group, confidence and elderly flag → IoU tracking with EMA smoothing and hysteresis.
2. A controlled comparison of three CNNs, reported with MAE, accuracy, precision, recall and F1, *per age group*.
3. An elderly-focused analysis: the bias of predicted age per group, the confusion between Middle-Aged and Elderly, and a validation-tuned threshold.
4. A robustness study (lighting, gamma, blur, rotation, resolution, occlusion) and a learned temporal model (GRU, Algorithm 5) that is compared with simpler aggregators.
""")

# =====================================================================================  II
md(r"""
## II. Problem Statement and Analysis

**Formal definition.** Given an RGB video frame $I_t$, find the set of faces $\{b_j\}$ (bounding boxes with 5 landmarks) and, for each face, predict an age $\hat a_j \in [0, 100]$, an age group $\hat g_j \in \mathcal{G} = \{\text{Child},\ \text{Young Adult},\ \text{Middle-Aged},\ \text{Elderly}\}$, a confidence $c_j \in [0,1]$ and a binary elderly flag $e_j$, fast enough for live video (at least 15 frames per second, Assumption 9).

**Age groups.** Child 0–17 (18 is the age of legal adulthood), Young Adult 18–39, Middle-Aged 40–59, Elderly 60+ (WHO definition [21]). The bands are 20 years wide except for the two open ends.

**Underlying issues.** Each issue below is a reason why the task is harder than it looks, and each is answered by a design choice in Section V.

| # | Issue | Why it matters | Answer in this study |
|---|---|---|---|
| 1 | Age is continuous, the output is a group | A 59- and a 60-year-old look the same but fall into different groups; errors near 17/18, 39/40 and 59/60 are unavoidable | Predict a full age distribution; derive the group from it; analyse boundary errors separately |
| 2 | Apparent age ≠ real age | People age at different speeds (genes, sun, smoking); the label is the real age, the image shows the apparent age | Soft (Gaussian) labels that do not punish a near miss as hard as a far miss |
| 3 | Class imbalance | Only 11.3 % of images are 60+; a model that never says "Elderly" is still 88.7 % right on elderly-vs-rest | Per-class P/R/F1, square-root balanced sampling, validation-tuned threshold |
| 4 | Regression to the mean | Predictions of old faces are pulled towards the mean age (≈ 33 years) | Measure the signed error per group; lower the elderly threshold accordingly |
| 5 | Label noise | Some UTKFace ages were estimated, not known; peaks at round ages (Fig. 2) | Soft labels; report results honestly; Assumption 3 |
| 6 | Domain shift to the webcam | Different crop, lighting, blur, resolution and expression than the training images | Landmark alignment to the UTKFace template, webcam-like augmentation, robustness study |
| 7 | Real-time constraint | Detection and age estimation for every face in every frame | GPU, mixed precision, one batch for all faces of a frame, speed measured per stage |
| 8 | Prediction flicker | Frame-by-frame labels jump between groups | Tracking + recurrent aggregation (EMA, GRU) + hysteresis |
""")

# =====================================================================================  III
md(r"""
## III. Theoretical Background

### A. Computer Vision and Face Detection
A digital colour image is a tensor $I \in \{0,\dots,255\}^{H\times W\times 3}$. Computer vision turns such tensors into decisions, and face detection is the first decision: *where* are the faces? Classical detectors slid a window over the image at many scales and asked a classifier "face or not?" for every window. Viola and Jones [5] made this fast with Haar-like features, an integral image and a cascade that rejects most windows after a few cheap tests. Their detector works for frontal faces in good light, but fails on turned, small or badly lit faces.

CNN detectors learn the features instead. They place *anchors* (reference boxes of several sizes) at every position of a feature map, predict for each anchor a face score and a box offset, and remove duplicate boxes with *non-maximum suppression* (NMS): the box with the highest score is kept and every box that overlaps it by more than a threshold is removed. Overlap is measured with the intersection over union
$$\text{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}.$$
**MTCNN** [1] is a cascade of three small CNNs (P-Net, R-Net, O-Net) that refine the candidate boxes step by step and also predict 5 facial landmarks. **RetinaFace** [2] is a single-stage detector: a ResNet-50 backbone with a feature pyramid detects faces of all sizes in one pass and jointly predicts the box, the face score and 5 landmarks (eyes, nose tip, mouth corners). On the "hard" subset of the WIDER FACE benchmark [4] (small, occluded and turned faces), RetinaFace reaches an average precision of 91.4 % [2], compared with 60.7 % for MTCNN [1]. The landmarks are as important as the box for this study: they allow every face to be rotated and scaled into the same position as the training faces (Section VI-B).

### B. CNN Fundamentals for Facial Feature Extraction
A convolutional layer slides small learned filters over its input and produces one *feature map* per filter (equation in Section VI-D). Three properties make convolution suitable for faces: *local connectivity* (a wrinkle is a local pattern), *weight sharing* (the same wrinkle detector is useful everywhere on the face) and *translation equivariance* (a shifted face gives shifted feature maps). A non-linear activation, usually ReLU $\sigma(u)=\max(0,u)$, follows each convolution. *Pooling* (max or average over a small window) halves the spatial size, makes the features robust to small shifts and lets later layers see a larger part of the face: the *receptive field* grows with depth. *Batch normalisation* standardises each channel over the mini-batch, which stabilises and speeds up training.

Stacked layers form a feature hierarchy: the first layers respond to edges and colour blobs, middle layers to textures such as skin and hair, deep layers to parts and their arrangement (eye bags, nasolabial folds, grey hair) [19]. Very deep plain networks are hard to optimise; **residual learning** [6] adds an identity shortcut, $y=\mathcal{F}(x)+x$, so that a block only has to learn a correction to its input, and gradients flow through the shortcut. ResNet-50 stacks 16 such bottleneck blocks. **ConvNeXt** [26] is a modern pure CNN that borrows design choices from vision transformers (large 7×7 depth-wise kernels, LayerNorm, fewer activations) while remaining fully convolutional.

**Transfer learning.** A network pretrained on ImageNet [15] (1.28 million images, 1,000 classes) already contains general edge, texture and shape detectors. Fine-tuning such a network on 16,593 faces needs far less data and time than training from scratch, and usually generalises better. Testing this claim is RQ1.

### C. Facial Age Estimation and Age-Group Classification
There are three ways to train a CNN to predict age.
1. **Regression:** one output $\hat a$, trained with an L1 or L2 loss. Simple, but it gives no measure of uncertainty and is pulled towards the mean.
2. **Classification:** one class per age (or per age group), trained with cross-entropy. It gives probabilities, but treats age 59 as just as wrong as age 5 when the truth is 60.
3. **Distribution-based:** predict a full distribution $p_k$ over the ages $k=0,\dots,100$ and read the age as its expected value $\hat a=\sum_k k\,p_k$ (DEX [8]). *Label distribution learning* (DLDL [23]) replaces the one-hot target by a Gaussian centred on the true age, so that neighbouring ages share the target mass and a near miss is punished less than a far miss. DLDL-v2 [24] adds an L1 loss on the expected age, which optimises the MAE directly.

This study uses the distribution-based approach because one output gives everything the assignment asks for: the age (for MAE), the probability of each group, obtained by summing the probabilities of its ages, $P(g)=\sum_{k\in A_g}p_k$ (for the confidence), and the group decision (for accuracy, precision, recall and F1). A four-class group classifier could not report an MAE, and a pure regressor could not report a confidence. Ordinal methods such as CORAL [12] predict cumulative probabilities $P(a>k)$, which also give $P(a\ge 60)$ but not a full distribution.

### D. Deep Learning in Real-Time Image and Video Processing
A video is a stream of frames; at 15 frames per second (FPS) the whole pipeline has 66 ms per frame. The cost is detection (once per frame) plus age estimation (once per face). Three techniques make this fit: (i) a **GPU** runs the thousands of multiply-adds of a convolution in parallel; (ii) **batching** puts all faces of a frame into one tensor, so that the CNN runs once per frame rather than once per face; (iii) **mixed precision** [27] computes in 16-bit floating point, which halves memory traffic and uses the tensor cores of the GPU. *Latency* (time from capture to display) and *throughput* (frames per second) are the two speed measures. Because consecutive frames are almost identical, a video also contains *temporal* information: a person's age does not change between frames, so predictions of the same face can be combined over time. This requires **tracking**, i.e. linking each detection to the same person in the previous frame (here by maximum IoU).

### E. Recurrent Neural Networks for Temporal Information
A recurrent neural network (RNN) processes a sequence $x_1,\dots,x_T$ with a hidden state that carries information from one step to the next:
$$h_t=\tanh(W x_t + U h_{t-1} + b).$$
The same weights are used at every step, so an RNN handles sequences of any length. Training by back-propagation through time multiplies many Jacobians $\partial h_t/\partial h_{t-1}$; their product tends to vanish or explode, so plain RNNs forget long-range information. The **LSTM** [18] adds a cell state and three gates (input, forget, output) that control what is written, kept and read. The **GRU** [17] merges these into two gates, an update gate $z_t$ (how much of the state to replace) and a reset gate $r_t$ (how much of the past to use when proposing a new state); its equations are in Section VI-D.

For this study the "sequence" is the list of age distributions $p_1,\dots,p_T$ predicted for one tracked face. Frames differ in quality (blur, occlusion, a dark moment), so a good aggregator should *learn* to trust good frames more than bad ones. The simplest recurrent aggregator is the exponential moving average $h_t=\alpha h_{t-1}+(1-\alpha)p_t$, a GRU whose update gate is fixed to the constant $1-\alpha$. A learned GRU can make this weight depend on the input, which is tested in Section VIII-I.

### F. Prediction Confidence and Classification
The softmax turns the logits $z$ of a network into probabilities $p_k=e^{z_k}/\sum_j e^{z_j}$ that are positive and sum to one. The **confidence** of a decision is the probability of the chosen class; here, the probability of the predicted group $P(\hat g)$. Confidence is not correctness: deep networks are often *over*-confident, and a 90 % confidence is only meaningful if, among all predictions made with 90 % confidence, about 90 % are correct (*calibration*). Choosing the class with the highest probability (arg-max) treats all errors as equally costly. In elderly recognition, missing an elderly person (a false negative) is worse than a false alarm, so the elderly decision uses a **threshold** $\tau$ on $P(\text{Elderly})$: a lower $\tau$ catches more elderly people (higher recall) at the price of more false alarms (lower precision). The precision–recall curve shows this trade-off for every $\tau$, and $\tau$ must be chosen on validation data, never on the test set.
""")

# =====================================================================================  IV
md(r"""
## IV. Related Work

**Age estimation.** DEX [8] fine-tuned VGG-16 on the large but noisy IMDB-WIKI dataset and read the age as the expected value of a 101-way softmax. Compact models such as SSR-Net [10] and C3AE [11] trade a little accuracy for very small size, which suits mobile devices. CORAL [12] makes the ordinal structure of age explicit with rank-consistent binary outputs. DLDL [23] and DLDL-v2 [24] learn a Gaussian label distribution and add an expectation loss. MiVOLO [13] uses a vision transformer on the face and body crop. Paplhám and Franc [9] re-evaluated these methods under one protocol on UTKFace and other datasets. Their main finding, which shaped the design of this study, is that the backbone, the pre-training data and the input resolution matter more than the loss function: with an ImageNet-pretrained ResNet-50 on UTKFace they report an MAE of 4.75 for cross-entropy and 4.60 for DLDL-v2, while face-specific pre-training (FaRL, a transformer) reaches 3.87.

**Imbalance.** Yang *et al.* [25] showed that for imbalanced regression targets such as age, errors on rare targets are much larger than on frequent ones, and that re-weighting or smoothing the label distribution reduces them. Cui *et al.* [28] found that full inverse-frequency re-weighting over-corrects; square-root weighting is a common compromise, and it is used here.

**Bias against older faces.** Ganel *et al.* [20] found that both humans and AI systems underestimate the age of older faces and overestimate that of younger ones, and that the effect is larger in AI. This study measures the bias per group (Fig. 9) instead of assuming it away.

**Face detection.** MTCNN [1] (cascade, 3 stages), RetinaFace [2] (single stage, multi-task, highest accuracy on hard faces) and YuNet [3] (tiny, CPU-friendly) are the common choices.

*Table I. Representative age-estimation methods. MAE values are those reported by Paplhám and Franc [9] for UTKFace under their unified protocol; "–" = not reported in that protocol.*

| Method | Type | Key idea | UTKFace MAE [9] |
|---|---|---|---|
| DEX [8] | CNN (VGG-16) | 101-way softmax, expected value | – |
| SSR-Net [10] | compact CNN | soft stage-wise regression | – |
| CORAL [12] | CNN | rank-consistent ordinal regression | – |
| Cross-entropy, ResNet-50 (ImageNet) [9] | CNN | plain classification + expectation | 4.75 |
| DLDL-v2, ResNet-50 (ImageNet) [24], [9] | CNN | Gaussian label distribution + L1 on the expectation | 4.60 |
| FaRL + MLP [9] | ViT | face-specific pre-training | 3.87 |
| **This study** | CNN | DLDL-v2 + square-root balancing + elderly threshold + temporal GRU | see Table IV |

The figures in [9] use a different split, a different face crop and face-specific tricks, so they show the expected range rather than a direct comparison. As in the approved style of this report, the gap is stated plainly: none of the methods above reports elderly recall, the bias per age group, or behaviour on degraded webcam video.
""")

# =====================================================================================  V
md(r"""
## V. Design Choices and Justification

| Component | Choice | Justification |
|---|---|---|
| Face detector | RetinaFace, ResNet-50 backbone, on GPU (MobileNet-0.25 as a fast option) | Named in the assignment; highest accuracy on hard faces (WIDER FACE hard AP 91.4 % vs 60.7 % for MTCNN) [1], [2]; returns the 5 landmarks needed for alignment. |
| Face crop | Similarity transform of the 5 landmarks onto a template **measured on 400 UTKFace images** (Section VIII-C) | Makes webcam faces geometrically identical to training faces (Issue 6). A box plus a fixed margin does not correct roll or scale. |
| Dataset | UTKFace, aligned and cropped [7] | Exact age labels 0–116, so MAE can be computed; includes 2,688 faces aged 60+; 23,705 usable images. |
| Split | Stratified 70/15/15 by age group, seed 42 | Same group proportions in every split; test set used once, at the end. |
| Backbones | ResNet-50 [6] and ConvNeXt-Tiny [26] (ImageNet-pretrained), plus a 5-block CNN from scratch | ResNet-50 is the reference backbone of [9]; ConvNeXt-Tiny is a stronger pure CNN; the scratch CNN measures the value of transfer learning (RQ1). |
| Output head | 101-way softmax; age = expected value; group probability = summed mass | One head gives MAE, confidence and group (Section III-C). |
| Loss | DLDL-v2: cross-entropy with Gaussian labels ($\sigma=2$) + $0.1\times$ L1 on the expected age [23], [24] | Near misses cost less than far misses (Issues 1, 2, 5); best ImageNet-ResNet-50 loss family in [9]. |
| Imbalance | Square-root balanced sampling: $P(\text{draw } i)\propto n_{g_i}^{-1/2}$ | Full balancing (each group 25 %) teaches the network a false prior and inflates elderly false alarms; square-root balancing roughly doubles the elderly share without that distortion [28]. |
| Elderly decision | $P(\text{Elderly}) \ge \tau$, $\tau$ maximises the validation Elderly F1 | Corrects the under-estimation bias (Issue 4) without touching the test set. |
| Augmentation | random resized crop, flip, rotation ±15°, brightness/contrast ±30 %, saturation, blur, **webcam-like low resolution** (64–128 px) — all on the GPU | Simulates webcam lighting, pose, focus and resolution (Issue 6); moving augmentation to the GPU and dropping an inefficient memory format cut one epoch from 6.5 min to 45 s. |
| Test-time | Horizontal-flip test-time augmentation (TTA) | Averages two views of each face at almost no cost. |
| Temporal | IoU tracker + EMA ($\alpha=0.6$) + hysteresis in the live app; learned GRU studied offline | Stable labels (Issue 8); GRU answers the RNN part of the study (RQ3, H3). |
| Training | AdamW [16], backbone LR $10^{-4}$, head LR $10^{-3}$, 1 frozen warm-up epoch, cosine decay, mixed precision [27], batch 64, best epoch by validation MAE | Standard fine-tuning recipe; model selection never uses the test set. |
""")

# =====================================================================================  VI
md(r"""
## VI. Methodology

### A. System Overview

```
 Webcam / video frame I_t
        │
        ▼
 RetinaFace (ResNet-50) ──► boxes b_j, scores s_j, 5 landmarks l_j      keep s_j ≥ 0.9, size ≥ 40 px
        │
        ▼
 Similarity warp of l_j onto the UTKFace template ──► 200×200 aligned face
        │
        ▼
 Resize 224×224, ImageNet normalisation, + flipped copy (TTA), all faces in one batch
        │
        ▼
 CNN f_θ (ConvNeXt-T / ResNet-50) + softmax ──► p ∈ R^101   (age distribution)
        │
        ├─► age        â = Σ k·p_k
        ├─► groups     P(g) = Σ_{k∈A_g} p_k  → group, confidence
        └─► elderly    P(E) ≥ τ
        │
        ▼
 IoU tracker ─► recurrent smoothing h_t = α h_{t-1} + (1-α) p_t ─► hysteresis ─► red box "ELDERLY 87% (~71y)"
```
*Fig. 1. Overview of the real-time elderly recognition pipeline.*

### B. Face Alignment
For a detected face with landmarks $l\in\mathbb{R}^{5\times2}$ and the template $m\in\mathbb{R}^{5\times2}$ (Section VIII-C), the similarity transform $S$ (rotation $R_\phi$, scale $s$, translation $t$) is the least-squares solution of
$$\min_{s,\phi,t}\ \sum_{i=1}^{5}\big\|\,s R_\phi\, l_i + t - m_i\big\|^2 ,$$
computed robustly (least median of squares) with OpenCV. The face is warped with $S$ into a 200×200 image, exactly the size and geometry of the UTKFace training images.
""")

md(r"""
### C. Notation

| Symbol | Meaning |
|---|---|
| $\mathcal{D}=\{(x_i,a_i)\}_{i=1}^{N}$ | dataset of $N$ face images with ages |
| $x_i \in \mathbb{R}^{3\times224\times224}$ | normalised face image |
| $a_i \in \{0,\dots,100\}$ | true age (clipped at 100) |
| $K = 101$ | number of age classes |
| $f_\theta$ | CNN with parameters $\theta$; $z=f_\theta(x)\in\mathbb{R}^K$ logits |
| $p_k$ | softmax probability of age $k$ |
| $q_k(a)$ | Gaussian target distribution centred on age $a$ with width $\sigma$ |
| $\hat a$ | predicted (expected) age |
| $\mathcal{G}=\{C,Y,M,E\}$ | groups Child, Young Adult, Middle-Aged, Elderly |
| $A_C=\{0..17\},A_Y=\{18..39\},A_M=\{40..59\},A_E=\{60..100\}$ | ages of each group |
| $P(g)$, $\hat g$ | probability of group $g$; predicted group |
| $n_g$ | number of training images in group $g$ |
| $\tau$ | elderly decision threshold; $\delta$ hysteresis margin |
| $l_j$, $m$, $S_j$ | landmarks of face $j$, landmark template, similarity transform |
| $p^{(j)}_t$, $h^{(j)}_t$ | age distribution of face $j$ in frame $t$; its smoothed / recurrent state |
| $\alpha$ | EMA factor; $z_t, r_t$ GRU update and reset gates |
| $B$, $\eta$, $\lambda$, $\gamma$ | mini-batch, learning rate, weight decay, weight of the L1 term |
""")

md(r"""
### D. Model Equations

Convolution (output channel $c'$ at position $(u,v)$, activation $\sigma$):
$$Y_{c'}(u,v)=\sigma\Big(\sum_{c}\sum_{m,n} W_{c',c}(m,n)\,X_c(u+m,\,v+n)+b_{c'}\Big)$$

Residual block [6]: $\quad y=\mathcal{F}(x,\{W_l\})+x$

Softmax over ages: $\quad p_k=\dfrac{\exp(z_k)}{\sum_{j=0}^{K-1}\exp(z_j)}$

Gaussian label distribution [23]: $\quad q_k(a)=\dfrac{\exp\!\big(-(k-a)^2/2\sigma^2\big)}{\sum_{j=0}^{K-1}\exp\!\big(-(j-a)^2/2\sigma^2\big)},\ \ \sigma=2$

Training loss (DLDL-v2 [24]) on a mini-batch:
$$\mathcal{L}(\theta)=\frac{1}{|B|}\sum_{i\in B}\Big[-\sum_{k=0}^{K-1} q_k(a_i)\log p_k(x_i;\theta)\;+\;\gamma\,\Big|\sum_{k}k\,p_k(x_i;\theta)-a_i\Big|\Big],\qquad \gamma=0.1$$
(with $\sigma\to0$ and $\gamma=0$ this is the plain cross-entropy of DEX [8]).

Square-root balanced sampling: $\quad \Pr(\text{draw } i)\ \propto\ n_{g_i}^{-1/2}$  (full balancing: $\propto n_{g_i}^{-1}$)

Expected age (DEX) [8]: $\quad \hat a=\sum_{k=0}^{100}k\,p_k$

Group probability, predicted group and confidence:
$$P(g)=\sum_{k\in A_g}p_k,\qquad \hat g=\arg\max_{g\in\mathcal{G}}P(g),\qquad \text{conf}=P(\hat g)$$

Elderly rule (single image): $\quad e = \mathbb{1}\big[P(E)\ge\tau\big]$; if $e=0$ the group is $\arg\max_{g\neq E}P(g)$.

Elderly rule with hysteresis (video): $\quad e_t=\begin{cases}\mathbb{1}[P_t(E)\ge\tau-\delta] & e_{t-1}=1\\ \mathbb{1}[P_t(E)\ge\tau+\delta] & e_{t-1}=0\end{cases},\quad \delta=0.05$

EMA recurrence for face $j$: $\quad h^{(j)}_t=\alpha\,h^{(j)}_{t-1}+(1-\alpha)\,p^{(j)}_t,\quad \alpha=0.6$

GRU temporal model [17] with input $x_t=\log p_t$:
$$z_t=\sigma(W_z x_t+U_z h_{t-1}+b_z),\qquad r_t=\sigma(W_r x_t+U_r h_{t-1}+b_r),$$
$$\tilde h_t=\tanh\big(W_h x_t+U_h(r_t\odot h_{t-1})+b_h\big),\qquad h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t,$$
$$q=\text{softmax}\Big(W_o h_T+b_o+\log\tfrac{1}{T}\textstyle\sum_{t}p_t\Big).$$
The last term is a residual connection: the GRU starts from the average prediction and learns a correction. The EMA is the special case of a GRU whose update gate is fixed, $z_t=1-\alpha$, and whose candidate state is the current prediction, $\tilde h_t=p_t$.
""")

md(r"""
### E. Algorithms

**Algorithm 1 — Training an age CNN**
> **Input:** $\mathcal{D}_{train}$, $\mathcal{D}_{val}$, epochs $T$, warm-up epochs $T_w$, learning rates $\eta_{bb}$, $\eta_{head}=10\,\eta_{bb}$, weight decay $\lambda$, $\sigma$, $\gamma$
> **Output:** best parameters $\theta^{*}$
> 1. Initialise the backbone from ImageNet weights (scratch CNN: random); initialise the $K$-way head randomly.
> 2. **for** $t = 1,\dots,T$ **do**
> 3. &nbsp;&nbsp;&nbsp;Freeze the backbone if $t\le T_w$.
> 4. &nbsp;&nbsp;&nbsp;**for** each mini-batch $B$ drawn with $\Pr(i)\propto n_{g_i}^{-1/2}$ **do**
> 5. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Augment $x_i$ on the GPU; $p \leftarrow \text{softmax}(f_\theta(x_i))$; compute $\mathcal{L}(\theta)$ (Section VI-D).
> 6. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$\eta \leftarrow \eta_0\cdot\tfrac12\big(1+\cos(\pi s/S)\big)$ for step $s$ of $S$; $\ \theta \leftarrow \text{AdamW}(\theta, \nabla_\theta\mathcal{L}, \eta, \lambda)$
> 7. &nbsp;&nbsp;&nbsp;**end for**
> 8. &nbsp;&nbsp;&nbsp;$\text{MAE}_{val} \leftarrow \frac{1}{|\mathcal{D}_{val}|}\sum|\hat a_i-a_i|$; **if** it is the best so far, $\theta^{*} \leftarrow \theta$.
> 9. **end for**; **return** $\theta^{*}$

**Algorithm 2 — Age, group and confidence for one aligned face**
> **Input:** aligned face $x$, $\theta^{*}$, $\tau$ · **Output:** $\hat a$, $\hat g$, conf, $e$
> 1. Resize $x$ to $224\times224$; normalise with the ImageNet mean and standard deviation.
> 2. $p \leftarrow \tfrac12\big[\text{softmax}(f_{\theta^{*}}(x)) + \text{softmax}(f_{\theta^{*}}(\text{flip}(x)))\big]$
> 3. $\hat a \leftarrow \sum_k k\,p_k$; $\ P(g) \leftarrow \sum_{k\in A_g}p_k\ \ \forall g\in\mathcal{G}$
> 4. $e \leftarrow \mathbb{1}[P(E)\ge\tau]$; $\ \hat g \leftarrow E$ if $e$ else $\arg\max_{g\ne E}P(g)$; $\ \text{conf} \leftarrow P(\hat g)$

**Algorithm 3 — Real-time multi-face pipeline**
> **Input:** video stream $\{I_t\}$, $\theta^{*}$, $\tau$, $\alpha$, $\delta$ · **Output:** annotated frames
> 1. **for** each frame $I_t$ **do**
> 2. &nbsp;&nbsp;&nbsp;$\{(b_j, l_j, s_j)\} \leftarrow \text{RetinaFace}(I_t)$; keep faces with $s_j \ge 0.9$ and size $\ge 40$ px.
> 3. &nbsp;&nbsp;&nbsp;$x_j \leftarrow \text{warp}(I_t, S_j)$ with $S_j$ from Section VI-B; stack all $x_j$ into one batch.
> 4. &nbsp;&nbsp;&nbsp;$p^{(j)}_t \leftarrow$ Algorithm 2 (steps 1–2) on the batch.
> 5. &nbsp;&nbsp;&nbsp;Match each $b_j$ to the unmatched track with the highest IoU $\ge 0.3$; otherwise start a new track; delete tracks unseen for more than 5 frames.
> 6. &nbsp;&nbsp;&nbsp;$h^{(j)}_t \leftarrow \alpha h^{(j)}_{t-1} + (1-\alpha)p^{(j)}_t$; derive $\hat a$, $P(g)$ from $h^{(j)}_t$; update $e^{(j)}_t$ with hysteresis.
> 7. &nbsp;&nbsp;&nbsp;Draw a red box and "ELDERLY $P(E)$ % (~$\hat a$ y)" if $e^{(j)}_t=1$, else a green box and "$\hat g$ conf % (~$\hat a$ y)"; draw the FPS.
> 8. **end for**

**Algorithm 4 — Evaluation and threshold selection**
> 1. Predict $P(E)$ for every validation image with $\theta^{*}$ (with TTA).
> 2. Compute the precision–recall curve of Elderly-vs-rest; $\tau \leftarrow \arg\max_\tau F_1(\tau)$ on validation.
> 3. Apply $\theta^{*}$ and $\tau$ **once** to the test set; report MAE (overall and per group), accuracy, per-class and macro precision, recall, F1, and the confusion matrix.

**Algorithm 5 — Learned temporal aggregation (GRU)**
> **Input:** frozen $\theta^{*}$, validation and test faces, sequence length $T=16$ · **Output:** GRU parameters $\psi^{*}$, test metrics
> 1. For each face build a synthetic webcam sequence $x_1,\dots,x_T$: per sequence a resolution level and a brightness random walk; per frame roll jitter ±10°, blur bursts, occlusion bursts and sensor noise.
> 2. $p_t \leftarrow \text{softmax}(f_{\theta^{*}}(x_t))$ for every frame (CNN frozen).
> 3. Train the GRU of Section VI-D on the **validation** sequences with the loss of Algorithm 1 (the CNN never saw these faces).
> 4. On the test sequences compare four aggregators of $p_1,\dots,p_T$: first frame only, mean, EMA, GRU.
""")

md(r"""
### F. Evaluation Metrics
$$\text{MAE}=\frac1N\sum_{i=1}^{N}|\hat a_i-a_i|,\qquad \text{Bias}_g=\frac{1}{N_g}\sum_{i:\,g_i=g}(\hat a_i-a_i),\qquad \text{Accuracy}=\frac1N\sum_{i=1}^{N}\mathbb{1}[\hat g_i=g_i]$$
$$\text{Precision}_g=\frac{TP_g}{TP_g+FP_g},\quad \text{Recall}_g=\frac{TP_g}{TP_g+FN_g},\quad F1_g=\frac{2\,\text{Precision}_g\,\text{Recall}_g}{\text{Precision}_g+\text{Recall}_g}$$
Macro averages are unweighted means over the four groups, so the small Elderly group counts as much as the large Young Adult group. A negative bias means the model makes people younger than they are. Speed: $\text{FPS}=\#\text{frames}/\text{seconds}$, measured per stage.
""")
