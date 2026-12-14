# Part 2 of the report: VII Implementation and VIII Experiments (executed by build_notebook.py)

# =====================================================================================  VII
md(r"""
## VII. Implementation

### A. Assumptions
1. Elderly = age ≥ 60 (WHO [21]). Groups: Child 0–17, Young Adult 18–39, Middle-Aged 40–59, Elderly 60+.
2. Ages above 100 are clipped to 100 (21 images).
3. UTKFace labels are partly estimated, so some label noise exists; 3 files with malformed names are removed.
4. UTKFace has no identity labels, so the same person may appear in more than one split (the split is not subject-exclusive); test results may therefore be slightly optimistic [9].
5. Faces with a detector score below 0.9 or smaller than 40×40 px are ignored.
6. Faces are frontal to moderately turned; extreme profiles are not supported (RetinaFace landmarks become unreliable).
7. Live faces are aligned to the same 5-point template as the training faces (Section VI-B), so training and test crops have the same geometry.
8. Speed is measured on an NVIDIA RTX 3060 (12 GB) GPU with 640×480 frames.
9. "Real-time" means at least 15 frames per second.
10. No labelled video of elderly people was available, so the temporal model is trained and tested on synthetic webcam-like sequences built from the validation and test faces (Algorithm 5).

### B. Environment and Code Organisation
Python 3.11, PyTorch 2.14 (CUDA 12.6), timm 1.0 (pretrained ResNet-50 and ConvNeXt-Tiny), batch-face 1.5 (RetinaFace), OpenCV, scikit-learn. **All code of the project is contained in this notebook.** Each module below is written to the `src/` package with `%%writefile`, so that the same code can be imported by later cells, run as a training script, and used by the live webcam application (`app.py`), which runs outside Jupyter because OpenCV windows can freeze inside a notebook on Windows.
""")

writefile("src/__init__.py", "**Package marker.**")
writefile("src/config.py", "**`config.py`** — paths, age groups (Assumption 1), seed and hyperparameters.")
writefile("src/data.py", "**`data.py`** — parses UTKFace file names (`age_gender_race_date.jpg.chip.jpg`), makes the stratified split, implements square-root balanced sampling, caches all images once as a memory-mapped `uint8` array and performs normalisation and augmentation on the GPU (one affine warp per image does crop, scale, rotation and flip together).")
writefile("src/models.py", "**`models.py`** — the scratch CNN, the pretrained backbones, the DEX read-out (expected age, group probabilities) and the DLDL-v2 loss of Section VI-D.")
writefile("src/train.py", "**`train.py`** — Algorithm 1. Saves the best checkpoint (by validation MAE), the training history, and the softmax outputs (with flip-TTA) for the validation and test sets, so that evaluation does not repeat inference.")
writefile("src/metrics.py", "**`metrics.py`** — Algorithm 4: MAE, accuracy, per-class and macro precision / recall / F1, threshold selection on validation.")
writefile("src/detector.py", "**`detector.py`** — RetinaFace wrapper with the filters of Assumption 5, and the landmark alignment of Section VI-B. The template constant is the value measured in Section VIII-C.")
writefile("src/pipeline.py", "**`pipeline.py`** — Algorithm 3: age estimator, IoU tracker with EMA recurrence and hysteresis, drawing of boxes and labels.")
writefile("src/temporal.py", "**`temporal.py`** — image perturbations for the robustness study and Algorithm 5 (synthetic webcam sequences, EMA and GRU aggregators).")
writefile("app.py", "**`app.py`** — the live application. Run `python app.py` for the webcam (press *q* to quit), or `python app.py --source video.mp4 --save outputs/demo.mp4` for a video file.")

md(r"""
### C. Setup
""")
code(r'''
import sys, json, time, random, platform, subprocess, importlib
from pathlib import Path

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display

import src.config as C, src.data, src.models, src.metrics, src.detector, src.pipeline, src.temporal
for m in (C, src.data, src.models, src.metrics, src.detector, src.pipeline, src.temporal):
    importlib.reload(m)                       # pick up the files written above
from src.data import load_utkface, make_splits, balanced_sampler, denormalize, load_cache, gpu_preprocess
from src.metrics import outputs_from_probs, predict_groups, choose_tau, summarize, per_group_table, group_confusion
from src.models import build_model, predict_probs
from src.detector import FaceDetector, UTK_TEMPLATE, align_face
from src.pipeline import ElderlyPipeline, draw
from src import temporal as TM

def seed_everything(seed=C.SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_everything()
C.OUTPUTS_DIR.mkdir(exist_ok=True); C.MODELS_DIR.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
R = {}                                        # numbers quoted in the text are collected here

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
GROUP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # Child, Young Adult, Middle-Aged, Elderly
MODEL_COLORS = {"custom": "#9aa0a6", "resnet50": "#257de0", "convnext_tiny": "#00b894"}

def clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)

print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | "
      f"{torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}")
''')

md(r"""
### D. Hyperparameters

*Table II. Training configuration of the three models (all: batch 64, input 224×224, AdamW, cosine decay, mixed precision, model selection by validation MAE).*

| Model | Init | Epochs | LR (backbone / head) | Weight decay | Loss | Sampling |
|---|---|---|---|---|---|---|
| Custom CNN | random | 15 | $10^{-3}$ / $10^{-2}$ | $10^{-4}$ | DLDL-v2 ($\sigma=2,\gamma=0.1$) | square-root |
| ResNet-50 (elderly-aware) | ImageNet | 20 (1 frozen) | $10^{-4}$ / $10^{-3}$ | 0.05 | DLDL-v2 | square-root |
| ConvNeXt-Tiny (elderly-aware) | ImageNet-22k → 1k | 20 (1 frozen) | $10^{-4}$ / $10^{-3}$ | 0.05 | DLDL-v2 | square-root |

The scratch CNN has five blocks of two 3×3 convolutions with batch normalisation and ReLU, each followed by 2×2 max-pooling (32, 64, 128, 256, 512 channels), then global average pooling, dropout 0.3 and a 101-way linear layer (4.8 M parameters; 224×224 input → 7×7×512 feature map).
""")

# =====================================================================================  VIII
md(r"""
## VIII. Experiments and Results

### A. Dataset and Exploratory Analysis
UTKFace [7] contains face images of people aged 0–116 with gender and ethnicity labels encoded in the file name. The aligned and cropped 200×200 version is used.
""")
old_code(14); old_code(15)
md(r"""*Fig. 2. Age distribution of UTKFace, coloured by age group. Peaks at ages 1 and 26 and at round ages (30, 40, 50, 60) indicate partly estimated labels (Assumption 3).*""")
old_code(17)
md(r"""*Fig. 3. Number of images per age group, gender and ethnicity. The Elderly group is the smallest class (11.3 %).*""")
old_code(19)
md(r"""*Fig. 4. Random UTKFace samples per age group (rows) with their age labels. Pose, lighting and expression vary even in this curated dataset.*

### B. Split, Sampling and Augmentation
The data is split 70 / 15 / 15, stratified by age group (Table III). The test split is used only once, for the final results.
""")
old_code(21)
md(r"""*Table III. Number of images (top) and share of each group in % (bottom) per split.*""")
code(r'''
cache = load_cache(splits)                        # (N,200,200,3) uint8, rows aligned with splits.csv
tr_rows = np.flatnonzero(splits.split.to_numpy() == "train")
groups_tr = splits.group.to_numpy()[tr_rows]
for name, power in [("no balancing", 0.0), ("square-root (used)", 0.5), ("full balancing", 1.0)]:
    draws = groups_tr[list(balanced_sampler(groups_tr, power=power))[:20000]]
    share = np.bincount(draws, minlength=4) / len(draws)
    print(f"{name:20s}", " ".join(f"{g}: {100*s:4.1f}%" for g, s in zip(C.GROUP_NAMES, share)))

seed_everything()
idx = np.sort(tr_rows[list(balanced_sampler(groups_tr))[:8]])
x8 = torch.from_numpy(cache[idx]).to(DEVICE)
fig, axes = plt.subplots(2, 8, figsize=(13, 3.6))
for j, (clean, aug) in enumerate(zip(gpu_preprocess(x8, train=False), gpu_preprocess(x8, train=True))):
    axes[0, j].imshow(denormalize(clean)); axes[1, j].imshow(denormalize(aug))
    clean_axes(axes[0, j]); clean_axes(axes[1, j])
    axes[0, j].set_title(f"{splits.age.iloc[idx[j]]} y", fontsize=8)
axes[0, 0].set_ylabel("original", fontsize=9); axes[1, 0].set_ylabel("augmented", fontsize=9)
plt.tight_layout(); plt.savefig(C.OUTPUTS_DIR / "fig_aug_batch.png"); plt.show()
''')
md(r"""*Fig. 5. Training images before (top) and after (bottom) GPU augmentation: crop, flip, rotation, lighting, low resolution and blur.*

Square-root sampling raises the Elderly share of the training draws from 11 % to about 19 % without pretending that every group is equally common, which full balancing (25 % each) would do.

### C. Measuring the UTKFace Face Template
To make live faces look like training faces, the 5 RetinaFace landmarks were measured on 400 training images (padded by 100 px so that the detector sees the whole face). The median position of each landmark is the alignment template of Section VI-B.
""")
code(r'''
detector = FaceDetector("resnet50", score_thr=0.9, min_size=20)
sample = splits[splits.split == "train"].sample(400, random_state=0)
PAD = 100
imgs = [cv2.copyMakeBorder(cv2.imread(p), PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(127, 127, 127)) for p in sample.path]
found = [max(f, key=lambda d: d["score"]) for f in detector.net(imgs, threshold=0.9, cv=True, return_dict=True, batch_size=32) if f]
kps = np.stack([np.asarray(f["kps"]) - PAD for f in found])
template = np.median(kps, 0)
mad = np.median(np.abs(kps - template), 0)
names = ["left eye", "right eye", "nose tip", "mouth left", "mouth right"]
display(pd.DataFrame({"x": template[:, 0], "y": template[:, 1], "MAD x": mad[:, 0], "MAD y": mad[:, 1]}, index=names).round(1))
print(f"faces detected: {len(found)}/{len(imgs)};  max |measured - constant in detector.py| = {np.abs(template - UTK_TEMPLATE).max():.2f} px")
R["template_found"] = len(found)
del detector; torch.cuda.empty_cache()

fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
for ax, p in zip(axes, sample.path[:4]):
    ax.imshow(Image.open(p)); ax.scatter(*UTK_TEMPLATE.T, c="#f2a600", s=14); clean_axes(ax)
plt.tight_layout(); plt.show()
''')
md(r"""*Fig. 6. The measured template (yellow) on four training images. All faces were detected and the median absolute deviation (MAD) of each landmark is only 2–5 px, so UTKFace faces are aligned very consistently and one template fits them all.*

### D. Training
The three models were trained with `src/train.py` (Algorithm 1, Table II). Training all three takes about one hour on the RTX 3060, so the cell below re-trains only when a checkpoint is missing (`RETRAIN = True` forces it).
""")
code(r'''
RUNS = {
    "custom":          "--arch custom --epochs 15 --lr 1e-3 --wd 1e-4 --sigma 2 --l1 0.1 --sampler sqrt",
    "resnet50":        "--arch resnet50 --epochs 20 --sigma 2 --l1 0.1 --sampler sqrt",
    "convnext_tiny":   "--arch convnext_tiny.fb_in22k_ft_in1k --epochs 20 --sigma 2 --l1 0.1 --sampler sqrt",
}
LABELS = {"custom": "Custom CNN (scratch)", "resnet50": "ResNet-50 (pretrained)", "convnext_tiny": "ConvNeXt-T (pretrained)"}
RETRAIN = False
for name, args in RUNS.items():
    if RETRAIN or not (C.MODELS_DIR / f"{name}.pt").exists():
        subprocess.run([sys.executable, "-m", "src.train", "--name", name, *args.split()], check=True)

hist = {n: pd.read_csv(C.OUTPUTS_DIR / f"{n}_history.csv") for n in RUNS}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for n, h in hist.items():
    axes[0].plot(h.epoch, h.val_mae, color=MODEL_COLORS[n], label=LABELS[n], lw=2)
    axes[1].plot(h.epoch, 100 * h.val_acc, color=MODEL_COLORS[n], lw=2)
axes[0].set(xlabel="Epoch", ylabel="Validation MAE (years)", ylim=(3.5, 12)); axes[1].set(xlabel="Epoch", ylabel="Validation group accuracy (%)")
axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(C.OUTPUTS_DIR / "fig_curves.png"); plt.show()
params = {n: sum(p.numel() for p in build_model(RUNS[n].split()[1], pretrained=False).parameters()) / 1e6 for n in RUNS}
display(pd.DataFrame({LABELS[n]: {"parameters (M)": params[n], "best val MAE": h.val_mae.min(), "best epoch": int(h.val_mae.idxmin()) + 1,
                                  "sec / epoch": h.secs.iloc[1:].mean()} for n, h in hist.items()}).T.round(2))
''')
md(r"""*Fig. 7. Validation MAE and group accuracy per epoch. The pretrained CNNs start far better than the scratch CNN and keep their lead.*

### E. Test-Set Results
The threshold $\tau$ of each model is chosen on its validation outputs (Algorithm 4) and then applied once to the test set. All numbers use flip-TTA.
""")
code(r'''
va, te = splits[splits.split == "val"], splits[splits.split == "test"]
a_va, y_va, a_te, y_te = va.age.to_numpy(), va.group.to_numpy(), te.age.to_numpy(), te.group.to_numpy()
va_rows, te_rows = np.flatnonzero(splits.split.to_numpy() == "val"), np.flatnonzero(splits.split.to_numpy() == "test")
PRED = {n: np.load(C.OUTPUTS_DIR / f"{n}_preds.npz") for n in RUNS}
TAU = {n: choose_tau(outputs_from_probs(PRED[n]["val"])[1], y_va) for n in RUNS}

rows = []
for n in RUNS:
    for rule, t in [("arg-max", None), ("τ from val", TAU[n])]:
        rows.append({"Model": LABELS[n], "Elderly rule": rule, "τ": np.nan if t is None else t, **summarize(a_te, y_te, PRED[n]["test"], t)})
results = pd.DataFrame(rows).set_index(["Model", "Elderly rule"])
display(results.style.format("{:.3f}", na_rep="–").format("{:.2f}", subset=["MAE", "MAE 60+"]))

# main model = lowest validation MAE (the test set is not used for the choice)
MAIN = min(RUNS, key=lambda n: hist[n].val_mae.min())
tau = TAU[MAIN]
(C.OUTPUTS_DIR / "elderly_threshold.json").write_text(json.dumps({"model": MAIN, "tau": tau}))
R.update(main=MAIN, main_name=LABELS[MAIN], tau=tau)
for n in RUNS:
    for rule, k in [("arg-max", "argmax"), ("τ from val", "tau")]:
        r = results.loc[(LABELS[n], rule)]
        R.update({f"{n}_{k}_{c}": r[col] for c, col in [("mae", "MAE"), ("mae60", "MAE 60+"), ("acc", "Accuracy"), ("macroF1", "Macro F1"),
                                                          ("eP", "Elderly P"), ("eR", "Elderly R"), ("eF1", "Elderly F1")]})
R.update({f"main_{c}": R[f"{MAIN}_tau_{c}"] for c in ["mae", "mae60", "acc", "macroF1", "eP", "eR", "eF1"]})
R.update({f"main_argmax_{c}": R[f"{MAIN}_argmax_{c}"] for c in ["mae", "mae60", "acc", "macroF1", "eP", "eR", "eF1"]})
print(f"Main model (lowest validation MAE): {LABELS[MAIN]},  τ = {tau:.3f}")
''')
md(r"""*Table IV. Test results of the three models with the arg-max rule and with the validation-tuned elderly threshold τ. MAE in years; "MAE 60+" is the MAE of the elderly test faces only; P/R/F1 of the Elderly class are elderly-vs-rest.*""")

code(r'''
from sklearn.metrics import precision_recall_curve
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
for n in [m for m in RUNS if m != "custom"]:
    _, g = outputs_from_probs(PRED[n]["val"])
    prec, rec, thr = precision_recall_curve(y_va == C.ELDERLY_IDX, g[:, C.ELDERLY_IDX])
    axes[0].plot(rec, prec, color=MODEL_COLORS[n], lw=2, label=LABELS[n])
    i = np.argmin(np.abs(thr - TAU[n])); axes[0].scatter(rec[i], prec[i], color=MODEL_COLORS[n], s=40, zorder=3)
    axes[0].annotate(f"τ={TAU[n]:.2f}", (rec[i], prec[i]), xytext=(6, -12), textcoords="offset points", fontsize=8)
axes[0].set(xlabel="Elderly recall", ylabel="Elderly precision", xlim=(0.4, 1.01), ylim=(0.4, 1.01)); axes[0].legend(frameon=False, fontsize=8, loc="lower left")

cm = group_confusion(y_te, outputs_from_probs(PRED[MAIN]["test"])[1], tau)
axes[1].imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        axes[1].text(j, i, f"{100*cm[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white" if cm[i, j] > 0.5 else "#191919")
axes[1].set_xticks(range(4), C.GROUP_NAMES, rotation=20, fontsize=8); axes[1].set_yticks(range(4), C.GROUP_NAMES, fontsize=8)
axes[1].set(xlabel="Predicted group", ylabel="True group"); axes[1].grid(False)
plt.tight_layout(); plt.savefig(C.OUTPUTS_DIR / "fig_pr_confusion.png"); plt.show()

pg = per_group_table(a_te, y_te, PRED[MAIN]["test"], tau)
display(pg.style.format("{:.3f}").format("{:.2f}", subset=["MAE", "Mean error (bias)"]).format("{:.0f}", subset=["Support"]))
R.update(cm_C_as_E=cm[0, 3], cm_E_as_M=cm[3, 2], cm_M_as_E=cm[2, 3], cm_C_as_C=cm[0, 0], cm_Y_as_Y=cm[1, 1], cm_M_as_M=cm[2, 2], cm_Y_as_M=cm[1, 2], cm_M_as_Y=cm[2, 1])
R.update({f"bias_{g}": pg.loc[g, "Mean error (bias)"] for g in C.GROUP_NAMES}); R.update({f"mae_{g}": pg.loc[g, "MAE"] for g in C.GROUP_NAMES})
R.update({f"f1_{g}": pg.loc[g, "F1"] for g in C.GROUP_NAMES})
''')
md(r"""*Fig. 8. Left: precision–recall curve of Elderly-vs-rest on the validation set for the two pretrained models, with the chosen thresholds. Right: row-normalised test confusion matrix (%) of the main model with τ. Table V (below the figure): per-group test metrics of the main model; "bias" is the mean signed error (negative = predicted too young).*""")

code(r'''
bins = np.arange(0, 101, 5)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot([0, 100], [0, 100], color="#bbbbbb", lw=1, ls="--", label="perfect")
for n in RUNS:
    age_hat = outputs_from_probs(PRED[n]["test"])[0]
    b = np.digitize(a_te, bins) - 1
    mean_pred = [age_hat[b == k].mean() if (b == k).sum() >= 5 else np.nan for k in range(len(bins))]
    ax.plot(bins + 2.5, mean_pred, marker="o", ms=3, lw=2, color=MODEL_COLORS[n], label=LABELS[n])
ax.axvspan(60, 101, color="#f2a600", alpha=0.08); ax.axhline(60, color="#f2a600", lw=1)
ax.set(xlabel="True age (5-year bins)", ylabel="Mean predicted age", xlim=(0, 100), ylim=(0, 100)); ax.legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(C.OUTPUTS_DIR / "fig_bias.png"); plt.show()
for n in RUNS:
    age_hat = outputs_from_probs(PRED[n]["test"])[0]
    for lo, hi in [(60, 69), (70, 79), (80, 100)]:
        s = (a_te >= lo) & (a_te <= hi)
        R[f"bias_{n}_{lo}"] = (age_hat[s] - a_te[s]).mean()
        print(f"{LABELS[n]:32s} true age {lo}-{hi}: n={s.sum():4d}  mean error = {R[f'bias_{n}_{lo}']:+.2f} years")
R.update({f"main_bias_{lo}": R[f"bias_{MAIN}_{lo}"] for lo in (60, 70, 80)})
''')
md(r"""*Fig. 9. Mean predicted age against true age on the test set. Points below the dashed line mean that the model makes people younger than they are. The shaded band is the Elderly group; the horizontal line marks 60 years.*

**Correcting the bias.** Because the bias is systematic, it can be removed after training with a straight line fitted on the **validation** set, $\hat a_{cal}=c_1\hat a+c_0$ (least squares of the true age on the predicted age). The line is then applied unchanged to the test set. It changes only the reported age, not the group decision, which is already corrected by $	au$.
""")
code(r'''
age_va_hat = outputs_from_probs(PRED[MAIN]["val"])[0]
c1, c0 = np.polyfit(age_va_hat, a_va, 1)
age_te_hat = outputs_from_probs(PRED[MAIN]["test"])[0]
age_cal = np.clip(c1 * age_te_hat + c0, 0, 100)
old_mask = a_te >= 60
cal = pd.DataFrame({"MAE (all)": [np.abs(age_te_hat - a_te).mean(), np.abs(age_cal - a_te).mean()],
                    "MAE 60+": [np.abs(age_te_hat - a_te)[old_mask].mean(), np.abs(age_cal - a_te)[old_mask].mean()],
                    "bias 60+": [(age_te_hat - a_te)[old_mask].mean(), (age_cal - a_te)[old_mask].mean()],
                    "bias < 18": [(age_te_hat - a_te)[a_te < 18].mean(), (age_cal - a_te)[a_te < 18].mean()]},
                   index=["expected age (raw)", f"calibrated: {c1:.3f}·â {c0:+.2f}"])
display(cal.round(2))
R.update(cal_c1=c1, cal_c0=c0, cal_mae=cal.iloc[1, 0], cal_mae60=cal.iloc[1, 1], cal_bias60=cal.iloc[1, 2], raw_bias60=cal.iloc[0, 2],
         raw_mae60=cal.iloc[0, 1], raw_mae=cal.iloc[0, 0], cal_bias_child=cal.iloc[1, 3])
''')
md(r"""*Table VI. Effect of the validation-fitted linear age calibration on the test set (main model).*

### F. Sample Predictions and Error Analysis
""")
code(r'''
age_hat, gp = outputs_from_probs(PRED[MAIN]["test"])
pred_g = predict_groups(gp, tau)
rng = np.random.default_rng(1)

def show_faces(sel, title_fn, fname, ncol=8):
    nrow = int(np.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.55, 1.95 * nrow))
    for ax in np.ravel(axes): clean_axes(ax)
    for ax, i in zip(np.ravel(axes), sel):
        ok = pred_g[i] == y_te[i]
        ax.imshow(cache[te_rows[i]])
        for s in ax.spines.values(): s.set_visible(True); s.set_color("#00b894" if ok else "#e5484d"); s.set_linewidth(2.5)
        ax.set_title(title_fn(i), fontsize=6.8)
    plt.tight_layout(); plt.savefig(C.OUTPUTS_DIR / fname); plt.show()

label = lambda i: f"true {a_te[i]} · pred {age_hat[i]:.0f}\n{C.GROUP_NAMES[pred_g[i]]} {100*gp[i, pred_g[i]]:.0f}%"
show_faces(np.concatenate([rng.choice(np.flatnonzero(y_te == g), 4, replace=False) for g in range(4)]), label, "fig_samples_pred.png")
''')
md(r"""*Fig. 10. Random test faces, four per group: true age, predicted age, predicted group and confidence. Green frame = correct group, red = wrong group.*""")
code(r'''
old = np.flatnonzero(y_te == C.ELDERLY_IDX)
missed = old[np.argsort(gp[old, C.ELDERLY_IDX])][:8]                 # elderly with the lowest P(Elderly)
fa = np.flatnonzero((y_te != C.ELDERLY_IDX) & (pred_g == C.ELDERLY_IDX))
fa = fa[np.argsort(-gp[fa, C.ELDERLY_IDX])][:8]                      # non-elderly with the highest P(Elderly)
show_faces(np.concatenate([missed, fa]), lambda i: f"true {a_te[i]} · pred {age_hat[i]:.0f}\nP(Elderly) {100*gp[i, 3]:.0f}%", "fig_errors.png")
R.update(n_missed=int(((y_te == 3) & (pred_g != 3)).sum()), n_old=int((y_te == 3).sum()),
         n_false_alarm=int(((y_te != 3) & (pred_g == 3)).sum()), n_young=int((y_te != 3).sum()))
fa_all = np.flatnonzero((y_te != 3) & (pred_g == 3)); R["fa_share_50s"] = float((a_te[fa_all] >= 50).mean()) if len(fa_all) else 0.0
ms_all = np.flatnonzero((y_te == 3) & (pred_g != 3)); R["missed_share_60s"] = float((a_te[ms_all] <= 65).mean()) if len(ms_all) else 0.0
print(f"missed elderly: {R['n_missed']} of {R['n_old']} | false alarms: {R['n_false_alarm']} of {R['n_young']} non-elderly")
print(f"false alarms aged 50-59: {100*R['fa_share_50s']:.0f}% | missed elderly aged 60-65: {100*R['missed_share_60s']:.0f}%")
''')
md(r"""*Fig. 11. Top row: the eight elderly test faces with the lowest P(Elderly), i.e. the clearest misses. Bottom row: the eight non-elderly faces with the highest P(Elderly), i.e. the strongest false alarms.*

### G. Robustness to Lighting, Blur, Viewing Angle, Resolution and Occlusion
Every test image is perturbed with one condition at a time and passed through the main model (flip-TTA, same τ).
""")
code(r'''
ck = torch.load(C.MODELS_DIR / f"{MAIN}.pt", map_location=DEVICE)
net = build_model(ck["arch"], pretrained=False).to(DEVICE).eval(); net.load_state_dict(ck["state_dict"])

@torch.no_grad()
def eval_condition(kind, level, rows=te_rows, bs=128):
    out = []
    for i in range(0, len(rows), bs):
        x = TM.to_unit(torch.from_numpy(cache[rows[i:i + bs]]).to(DEVICE))
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(predict_probs(net, TM.normalize(TM.perturb(x, kind, level))).float().cpu())
    return torch.cat(out).numpy()

CONDITIONS = [("none", 0, "clean"), ("brightness", 0.4, "dark (×0.4)"), ("brightness", 0.6, "dim (×0.6)"), ("brightness", 1.5, "bright (×1.5)"),
              ("gamma", 2.0, "deep shadows (γ=2)"), ("gamma", 0.5, "washed out (γ=0.5)"),
              ("blur", 1.0, "blur σ=1"), ("blur", 2.5, "blur σ=2.5"), ("rotation", 15, "head roll 15°"), ("rotation", 30, "head roll 30°"),
              ("resolution", 48, "48 px face"), ("resolution", 24, "24 px face"), ("occlusion", 0.3, "mouth covered (30 %)"), ("occlusion", 0.5, "lower half covered")]
rob = []
for kind, level, name in CONDITIONS:
    s = summarize(a_te, y_te, eval_condition(kind, level), tau)
    rob.append({"Condition": name, "MAE": s["MAE"], "MAE 60+": s["MAE 60+"], "Accuracy": s["Accuracy"], "Elderly R": s["Elderly R"], "Elderly F1": s["Elderly F1"]})
rob = pd.DataFrame(rob).set_index("Condition")
display(rob.style.format("{:.3f}").format("{:.2f}", subset=["MAE", "MAE 60+"]).background_gradient(subset=["MAE"], cmap="Oranges"))
R.update({f"rob_{k}": v for k, v in rob["MAE"].items()}); R.update({f"robR_{k}": v for k, v in rob["Elderly R"].items()})
''')
md(r"""*Table VII. Test performance of the main model under single perturbations (one row per condition).*

### H. Effect of Facial Expression and Head Pose
UTKFace has no expression or pose labels, so these effects are judged on the examples in Figs. 10–11 and on the live demo, and discussed in Section IX-B. In-plane head roll is measured by the rotation rows of Table VII.

### I. Temporal Aggregation with a GRU (Algorithm 5)
Each validation face is turned into two and each test face into one synthetic 16-frame webcam sequence (Fig. 12). The frozen main CNN predicts an age distribution for every frame; the GRU is trained on the validation sequences only, and four aggregators are compared on the test sequences.
""")
code(r'''
g = torch.Generator().manual_seed(3)
frames = list(TM.video_frames(TM.to_unit(torch.from_numpy(cache[te_rows[[5]]]).to(DEVICE)), g))
fig, axes = plt.subplots(1, 8, figsize=(13, 1.9))
for ax, t in zip(axes, range(0, 16, 2)):
    ax.imshow(frames[t][0].permute(1, 2, 0).cpu()); clean_axes(ax); ax.set_title(f"frame {t + 1}", fontsize=8)
plt.tight_layout(); plt.show()

t0 = time.time()
P_va = TM.sequence_probs(net, cache, va_rows, n_rep=2, seed=1)
P_te = TM.sequence_probs(net, cache, te_rows, n_rep=1, seed=2)
ages_va = torch.as_tensor(np.tile(a_va, 2)); y_va3 = np.tile(y_va, 2)
print(f"sequences: val {tuple(P_va.shape)}, test {tuple(P_te.shape)}  ({time.time() - t0:.0f} s)")
gru = TM.train_gru(P_va, ages_va, epochs=30)
AGG = {"single frame": TM.agg_single, "mean of 16 frames": TM.agg_mean, "EMA (α = 0.6)": TM.agg_ema,
       "GRU (learned)": lambda P: TM.agg_gru(gru, P)}
temp = []
for name, f in AGG.items():
    q_va, q_te = f(P_va).numpy(), f(P_te).numpy()
    t_tau = choose_tau(outputs_from_probs(q_va)[1], y_va3)          # threshold re-tuned on the validation sequences
    temp.append({"Aggregator": name, "τ": t_tau, **summarize(a_te, y_te, q_te, t_tau)})
temp = pd.DataFrame(temp).set_index("Aggregator")
display(temp[["τ", "MAE", "MAE 60+", "Accuracy", "Macro F1", "Elderly R", "Elderly F1"]].style.format("{:.3f}").format("{:.2f}", subset=["MAE", "MAE 60+"]))
for key, name in [("single", "single frame"), ("mean", "mean of 16 frames"), ("ema", "EMA (α = 0.6)"), ("gru", "GRU (learned)")]:
    R[f"t_{key}"] = temp.loc[name, "MAE"]; R[f"tF1_{key}"] = temp.loc[name, "Elderly F1"]; R[f"tAcc_{key}"] = temp.loc[name, "Accuracy"]
''')
md(r"""*Fig. 12. Eight frames of one synthetic webcam sequence (brightness drift, roll jitter, blur and occlusion bursts, noise). Table VIII (below the figure): test results of the four temporal aggregators.*

### J. Unseen Multi-Face Images
To test the full pipeline (detection → alignment → CNN → decision) on images with several faces, unseen test faces of all four groups are placed at different sizes and positions on one canvas. Any photographs placed in `data/external/` are processed in the same way.
""")
code(r'''
pipe = ElderlyPipeline()                                # main model + validation τ from elderly_threshold.json

def make_group_photo(rows, size=(1280, 720), seed=0):
    rng = np.random.default_rng(seed)
    canvas = np.full((size[1], size[0], 3), (200, 205, 210), np.uint8)
    cols = (len(rows) + 1) // 2
    for k, r in enumerate(rows):
        s = int(rng.uniform(0.2, 0.3) * size[1])
        face = cv2.resize(cv2.cvtColor(cache[r], cv2.COLOR_RGB2BGR), (s, s))
        cx = int((k % cols + 0.5) * size[0] / cols + rng.uniform(-0.02, 0.02) * size[0])
        cy = int((k // cols + 0.5) * size[1] / 2 + rng.uniform(-0.04, 0.04) * size[1])
        y0, x0 = min(max(cy - s // 2, 0), size[1] - s), min(max(cx - s // 2, 0), size[0] - s)
        canvas[y0:y0 + s, x0:x0 + s] = face
    return canvas

rng = np.random.default_rng(7)
pick = [te_rows[rng.choice(np.flatnonzero(y_te == g))] for g in [3, 1, 3, 2, 0, 3, 2, 1]]
photo = make_group_photo(pick)
pipe.tracker.tracks = []
annotated, tracks = pipe(photo.copy())
plt.figure(figsize=(11, 6.2)); plt.imshow(annotated[..., ::-1]); clean_axes(plt.gca()); plt.tight_layout()
plt.savefig(C.OUTPUTS_DIR / "fig_group_photo.png"); plt.show()
print("true ages (left to right, top row then bottom row):", splits.age.to_numpy()[pick].tolist())
R["group_faces_found"] = len(tracks)

ext = sorted(p for p in C.EXTERNAL_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if C.EXTERNAL_DIR.exists() else []
for p in ext:
    img = cv2.imread(str(p)); pipe.tracker.tracks = []
    out, _ = pipe(img)
    plt.figure(figsize=(8, 8 * img.shape[0] / img.shape[1])); plt.imshow(out[..., ::-1]); clean_axes(plt.gca()); plt.title(p.name, fontsize=9); plt.show()
R["n_external"] = len(ext)
print(f"external photos processed: {len(ext)}")
''')
md(r"""*Fig. 13. The full pipeline on an unseen multi-face image built from eight test faces. Red boxes = flagged elderly with P(Elderly) and the expected age; green boxes = other groups with their confidence.*

### K. Real-Time Performance and Video Demo
Each stage is timed separately on 640×480 frames with 1, 3 and 6 faces (200 frames after 20 warm-up frames), for both RetinaFace backbones.
""")
code(r'''
def frame_with_faces(k, seed=0):
    rows = [te_rows[i] for i in np.random.default_rng(seed).choice(len(te_rows), k, replace=False)]
    if k == 1:
        return cv2.copyMakeBorder(cv2.resize(cv2.cvtColor(cache[rows[0]], cv2.COLOR_RGB2BGR), (220, 220)),
                                  130, 130, 210, 210, cv2.BORDER_CONSTANT, value=(200, 205, 210))
    return make_group_photo(rows, size=(640, 480), seed=seed)

def sync():
    if DEVICE == "cuda": torch.cuda.synchronize()

speed = []
for network in ["resnet50", "mobilenet"]:
    p = ElderlyPipeline(network=network)
    for k in [1, 3, 6]:
        frame = frame_with_faces(k, seed=k)
        t = dict.fromkeys(["detect", "align", "cnn", "track+draw"], 0.0); n = 0
        for it in range(220):
            f = frame.copy(); sync(); t0 = time.perf_counter()
            faces = p.detector(f); sync(); t1 = time.perf_counter()
            crops = [align_face(f, d["kps"]) for d in faces]; t2 = time.perf_counter()
            probs = p.estimator(crops) if crops else []; sync(); t3 = time.perf_counter()
            draw(f, p.tracker.update([d["box"] for d in faces], probs)); t4 = time.perf_counter()
            if it >= 20:
                n += 1
                for key, dt in zip(t, [t1 - t0, t2 - t1, t3 - t2, t4 - t3]): t[key] += dt
        ms = {key: 1000 * v / n for key, v in t.items()}
        speed.append({"Detector": f"RetinaFace-{network}", "Faces": k, "found": len(faces), **{f"{key} (ms)": v for key, v in ms.items()},
                      "total (ms)": sum(ms.values()), "FPS": 1000 / sum(ms.values())})
    del p; torch.cuda.empty_cache()
speed = pd.DataFrame(speed).set_index(["Detector", "Faces"])
display(speed.style.format("{:.1f}").format("{:.0f}", subset=["found"]))
R.update(fps1=speed.loc[("RetinaFace-resnet50", 1), "FPS"], fps3=speed.loc[("RetinaFace-resnet50", 3), "FPS"],
         fps6=speed.loc[("RetinaFace-resnet50", 6), "FPS"], fps6_mb=speed.loc[("RetinaFace-mobilenet", 6), "FPS"],
         fps1_mb=speed.loc[("RetinaFace-mobilenet", 1), "FPS"],
         ms_det=speed.loc[("RetinaFace-resnet50", 1), "detect (ms)"], ms_det_mb=speed.loc[("RetinaFace-mobilenet", 1), "detect (ms)"],
         ms_cnn1=speed.loc[("RetinaFace-resnet50", 1), "cnn (ms)"], ms_cnn6=speed.loc[("RetinaFace-resnet50", 6), "cnn (ms)"])
''')
md(r"""*Table IX. Time per stage and frames per second of the complete pipeline (CNN with flip-TTA). "found" = faces detected in the frame.*

**Video demo.** `app.py` runs the pipeline live on the webcam (Section VII-B). The cell below runs the same pipeline on a 90-frame video in which a group photo of unseen faces is panned, zoomed and darkened, to show tracking, smoothing and stable elderly labels under changing light. It then shows four frames of a real phone recording (four people walking outdoors in strong sunlight, 10.5 s, 720p, 30 fps) that was passed through the same pipeline with the final model; the annotated clip is `outputs/webcam_demo.webm`.
""")
code(r'''
import imageio.v2 as imageio
base = make_group_photo(pick, size=(1600, 900), seed=0)
pipe = ElderlyPipeline()
writer = imageio.get_writer(C.OUTPUTS_DIR / "demo_synthetic.gif", duration=0.08, loop=0)
shown, light = [], []
for t in range(90):
    zoom = 1.0 + 0.25 * np.sin(t / 89 * np.pi)
    w, h = int(1600 / zoom), int(900 / zoom); x0 = int((1600 - w) * t / 89); y0 = (900 - h) // 2
    gain = 0.55 + 0.45 * np.cos(t / 89 * 2 * np.pi) ** 2                     # light goes down to 55 % and back
    frame = np.clip(cv2.resize(base[y0:y0 + h, x0:x0 + w], (960, 540)) * gain, 0, 255).astype(np.uint8)
    out, tracks = pipe(frame)
    cv2.putText(out, f"frame {t + 1}  light {100*gain:.0f}%", (10, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if t % 3 == 0: writer.append_data(cv2.resize(out, (480, 270))[..., ::-1])
    if t in (0, 30, 45, 89): shown.append(out[..., ::-1].copy())
writer.close()
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, im in zip(axes.flat, shown): ax.imshow(im); clean_axes(ax)
plt.tight_layout(); plt.savefig(C.OUTPUTS_DIR / "fig_demo_frames.png"); plt.show()
print("tracks created during the video:", pipe.tracker.next_id, "(8 faces)")
R["demo_tracks"] = pipe.tracker.next_id

cam = C.OUTPUTS_DIR / "webcam_demo.mp4"
if cam.exists():
    cap = cv2.VideoCapture(str(cam)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); shots = []
    for f in np.linspace(0, n - 1, 4).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        if ok: shots.append(im[..., ::-1])
    fig, axes = plt.subplots(1, len(shots), figsize=(4 * len(shots), 3))
    for ax, im in zip(np.atleast_1d(axes), shots): ax.imshow(im); clean_axes(ax)
    plt.tight_layout(); plt.show()
R["webcam"] = cam.exists()
print("webcam recording found:", cam.exists())
''')
md(r"""*Fig. 14. Frames 1, 31, 46 and 90 of the video demo (pan, zoom and a drop in brightness to 55 %). Each face keeps its track and its label while the light changes. The animated version is saved as `outputs/demo_synthetic.gif`. The last row shows four evenly spaced frames of the real phone recording: the faces are found and tracked, almost all labels are Young Adult (the distant, small face is sometimes called Middle-Aged, as Table VII predicts for small faces), and no elderly alarm is raised in any of the 315 frames.*""")
code(r'''
def _py(v):
    return v.item() if hasattr(v, "item") else v
(C.OUTPUTS_DIR / "report_numbers.json").write_text(json.dumps({k: _py(v) for k, v in R.items()}, indent=1))
print(len(R), "numbers saved for the text")
''')
