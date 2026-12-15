# Not Missing the Elderly: Real-Time Age-Group Recognition from Faces

A live system that finds every face in a camera feed or video, estimates the person's age, and flags anyone aged **60 or over** with a red box. It is built to catch as many older people as possible, because a missed elderly person costs more than a false alarm.

![Labelled crowd demo](outputs/demo_crowd.gif)

*Green boxes show the predicted age group and age. The red box marks a person classed as **Elderly**. The full clip is in [`demo_video/`](demo_video/crowd_demo_LABELLED_720p.mp4).*

---

## Highlights

- **Full pipeline:** RetinaFace detection, 5-point face alignment, a CNN that predicts an age distribution, IoU tracking, and temporal smoothing.
- **Three CNNs compared:** a custom CNN trained from scratch (4.8M parameters), ResNet-50 and ConvNeXt-Tiny, all trained on UTKFace.
- **Built for elderly recall:** the decision threshold τ for P(age ≥ 60) is tuned on the validation set. The test set is never used for tuning.
- **Real time:** about 22 FPS end to end on an RTX 3060 with 6 faces in the frame (24 FPS with one face).
- **A finding worth knowing:** all three models make older faces look younger (people over 70 are under-estimated by 5 to 7 years). The report measures this bias and shows how lowering τ compensates for it.

## Results (held-out test set)

| Model | MAE (years) | MAE, age 60+ | Accuracy | Macro F1 | Elderly recall | Elderly F1 |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN (from scratch) | 6.05 | 9.24 | 80.1 % | 0.768 | 75.4 % | 0.738 |
| ResNet-50 (ImageNet) | 5.20 | 8.19 | 81.2 % | 0.775 | 77.7 % | 0.746 |
| **ConvNeXt-Tiny (IN-22k)** | **4.36** | **6.61** | **84.3 %** | **0.806** | **86.4 %** | **0.779** |

Groups are Child (0–17), Young Adult (18–39), Middle-Aged (40–59) and Elderly (60+, the WHO definition). All rows use the tuned threshold τ.

**Robustness (ConvNeXt-Tiny):** MAE stays under 4.6 years under dim light, gamma changes, blur σ = 2.5 and a 15° head roll. It rises to 7.4 years only when the face is 24 px wide.

**Temporal models:** over 16 degraded frames, a small trained **GRU** reduces MAE from 6.02 (a single frame) to 5.01.

The full write-up has the method, ablations, bias analysis, error gallery and discussion. Read it in [`Assignment04_Report.ipynb`](Assignment04_Report.ipynb), or as [HTML](Assignment04_Report.html) or [PDF](Assignment04_Report.pdf).

## How it works

```
frame ─► RetinaFace ─► 5-point alignment ─► CNN (101-way softmax over ages 0–100)
                                                │
                       expected age = Σ p(a)·a  ◄┤
                       P(elderly) = Σ_{a≥60} p(a) ◄┘
                                                │
                    IoU tracker + EMA smoothing ─► label + box (red if P(elderly) ≥ τ)
```

The age head follows **DEX** (classification over age bins). ConvNeXt-Tiny also uses a Gaussian label distribution and an L1 loss on the expected age (as in **DLDL-v2**), with square-root class-balanced sampling.

## Repository layout

```
├── app.py                      # live demo: webcam or video file
├── src/
│   ├── config.py               # paths, age groups, hyperparameters
│   ├── data.py                 # UTKFace parsing, stratified splits, image cache
│   ├── detector.py             # RetinaFace + 5-point alignment
│   ├── models.py               # custom CNN, timm backbones, DEX outputs
│   ├── train.py                # training CLI
│   ├── metrics.py              # MAE, bias, group metrics, threshold search
│   ├── pipeline.py             # age estimator, tracker, drawing
│   └── temporal.py             # video degradations, EMA and GRU aggregation
├── outputs/                    # figures, training histories, splits, saved metrics
├── demo_video/                 # labelled crowd demo (720p)
└── Assignment04_Report.*       # report: notebook, HTML and PDF
```

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

**Data:** download [UTKFace](https://susanqq.github.io/UTKFace/) and place the images in `data/utkface/UTKFace/`. The notebook creates the splits (`outputs/splits.csv`) and an image cache on the first run.

**Train** (about one hour for all three models on an RTX 3060):

```bash
python -m src.train --arch custom --epochs 25 --lr 1e-3 --name custom
python -m src.train --arch resnet50 --epochs 20 --name resnet50
python -m src.train --arch convnext_tiny.fb_in22k_ft_in1k --epochs 20 --sigma 2 --l1 0.1 --sampler sqrt --name convnext_tiny
```

**Run the live demo:**

```bash
python app.py                                         # webcam
python app.py --source clip.mp4 --save labelled.mp4   # video file
python app.py --network mobilenet                     # faster detector
```

Model weights (`models/*.pt`) are not in the repo because of their size. Train them with the commands above.

## Limitations

- UTKFace labels are noisy, and people over 80 are rare in it, so the model is least certain for the oldest faces.
- The 50–60 boundary is the hardest case: most false alarms are people in their 50s, and most missed elderly are in their 60s.
- Age from appearance is an estimate. This is a research prototype and must not be used to make decisions about individuals.

## Acknowledgements

- [UTKFace](https://susanqq.github.io/UTKFace/) dataset (Zhang, Song and Qi, CVPR 2017), for non-commercial research use.
- [batch-face](https://github.com/elliottzheng/batch-face) for RetinaFace, and [timm](https://github.com/huggingface/pytorch-image-models) for the pretrained backbones.
- The crowd demo uses free stock footage from Pexels.

Built for the Deep Learning course (Assignment 04) of the MS in Artificial Intelligence programme, Fall 2026.

## License

The code is released under the [MIT License](LICENSE). The dataset and the stock footage keep their own licenses.
