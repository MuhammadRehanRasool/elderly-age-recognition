# Part 3 of the report: IX Discussion, X Conclusion, GenAI statement, References (executed by build_notebook.py)
exec((ROOT / "nb_text_discussion.py").read_text(encoding="utf-8")) if (ROOT / "nb_text_discussion.py").exists() else None

md(r"""
## Generative AI Usage Statement

As required by the assignment instructions, the use of generative AI is stated here exactly. **Claude (Anthropic), used through the Claude Code assistant,** was used as follows:
1. **Research and planning.** Comparison of face detectors, CNN backbones, losses and datasets; three AI research agents were asked to argue for accuracy on the elderly group, robustness of the live demo, and marking risks, and their recommendations (square-root sampling, label distributions, landmark alignment, a learned GRU) were adopted after checking them against the cited papers.
2. **Code generation.** Claude wrote the code of all modules shown in Section VII-B (`config.py`, `data.py`, `models.py`, `train.py`, `metrics.py`, `detector.py`, `pipeline.py`, `temporal.py`, `app.py`) and of the experiment cells in Section VIII, and small self-tests for the tracker and the temporal module.
3. **Debugging.** (a) Windows "paging file is too small" / memory errors, caused by every DataLoader worker process loading the CUDA libraries — solved by caching the images once and augmenting on the GPU; (b) training that was 10 times slower than expected — profiled stage by stage and traced to the `channels_last` memory format, which was removed (one epoch went from 6.5 min to 45 s); (c) black image corners produced by the rotation augmentation; (d) an error in the brightness/contrast augmentation.
4. **Writing.** Claude drafted the text of this report from the results, in the style of the author's approved research proposal, and a separate study guide for the oral presentation.

The author defined the scope, chose between the options, provided the hardware and data, ran the training and the experiments, checked the code, figures and numbers, and is responsible for the final content. All reported results were produced by running the code in this notebook.
""")

md(r"""
## References
[1] K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, "Joint face detection and alignment using multitask cascaded convolutional networks," *IEEE Signal Process. Lett.*, vol. 23, no. 10, pp. 1499–1503, 2016.
[2] J. Deng, J. Guo, E. Ververas, I. Kotsia, and S. Zafeiriou, "RetinaFace: Single-shot multi-level face localisation in the wild," in *Proc. IEEE/CVF CVPR*, 2020, pp. 5203–5212.
[3] W. Wu, H. Peng, and S. Yu, "YuNet: A tiny millisecond-level face detector," *Mach. Intell. Res.*, vol. 20, no. 5, pp. 656–665, 2023.
[4] S. Yang, P. Luo, C. C. Loy, and X. Tang, "WIDER FACE: A face detection benchmark," in *Proc. IEEE CVPR*, 2016.
[5] P. Viola and M. Jones, "Rapid object detection using a boosted cascade of simple features," in *Proc. IEEE CVPR*, 2001.
[6] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE CVPR*, 2016.
[7] Z. Zhang, Y. Song, and H. Qi, "Age progression/regression by conditional adversarial autoencoder," in *Proc. IEEE CVPR*, 2017.
[8] R. Rothe, R. Timofte, and L. Van Gool, "Deep expectation of real and apparent age from a single image without facial landmarks," *Int. J. Comput. Vis.*, vol. 126, pp. 144–157, 2018.
[9] J. Paplhám and V. Franc, "A call to reflect on evaluation practices for age estimation: Comparative analysis of the state-of-the-art and a unified benchmark," in *Proc. IEEE/CVF CVPR*, 2024.
[10] T.-Y. Yang, Y.-H. Huang, Y.-Y. Lin, P.-C. Hsiu, and Y.-Y. Chuang, "SSR-Net: A compact soft stagewise regression network for age estimation," in *Proc. IJCAI*, 2018.
[11] C. Zhang, S. Liu, X. Xu, and C. Zhu, "C3AE: Exploring the limits of compact model for age estimation," in *Proc. IEEE/CVF CVPR*, 2019.
[12] W. Cao, V. Mirjalili, and S. Raschka, "Rank consistent ordinal regression for neural networks with application to age estimation," *Pattern Recognit. Lett.*, vol. 140, pp. 325–331, 2020.
[13] M. Kuprashevich and I. Tolstykh, "MiVOLO: Multi-input transformer for age and gender estimation," arXiv:2307.04616, 2023.
[14] R. R. Selvaraju *et al.*, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE ICCV*, 2017.
[15] J. Deng *et al.*, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE CVPR*, 2009.
[16] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
[17] K. Cho *et al.*, "Learning phrase representations using RNN encoder–decoder for statistical machine translation," in *Proc. EMNLP*, 2014.
[18] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997.
[19] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proc. IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.
[20] T. Ganel, C. Sofer, and M. A. Goodale, "Biases in human perception of facial age are present and more exaggerated in current AI technology," *Sci. Rep.*, vol. 12, 2022.
[21] World Health Organization, "Ageing and health," Fact sheet, 2025. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/ageing-and-health
[22] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE/CVF CVPR*, 2018.
[23] B.-B. Gao, C. Xing, C.-W. Xie, J. Wu, and X. Geng, "Deep label distribution learning with label ambiguity," *IEEE Trans. Image Process.*, vol. 26, no. 6, pp. 2825–2838, 2017.
[24] B.-B. Gao, H.-Y. Zhou, J. Wu, and X. Geng, "Age estimation using expectation of label distribution learning," in *Proc. IJCAI*, 2018, pp. 712–718.
[25] Y. Yang, K. Zha, Y.-C. Chen, H. Wang, and D. Katabi, "Delving into deep imbalanced regression," in *Proc. ICML*, 2021.
[26] Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF CVPR*, 2022.
[27] P. Micikevicius *et al.*, "Mixed precision training," in *Proc. ICLR*, 2018.
[28] Y. Cui, M. Jia, T.-Y. Lin, Y. Song, and S. Belongie, "Class-balanced loss based on effective number of samples," in *Proc. IEEE/CVF CVPR*, 2019.
""")
