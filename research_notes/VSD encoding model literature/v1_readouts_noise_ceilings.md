# Encoding models of primate V1: readout architectures, classical vs deep models, noise ceilings, small-data generalization

Verification legend:
- **[V]**: bibliographic details (and the numbers given) were checked this session against the publisher, PMC, bioRxiv or arXiv.
- **[M]**: from memory and not re-checked this session. The DOI or arXiv ID is believed correct but should be confirmed before citing. Numbers taken from memory are flagged.
- Species is stated for every entry. The literature on readout architectures is mostly **mouse**: Klindt, Lurz, Sinz, Walker, Ecker and Ustyuzhaninov all work in mouse. The primate anchors are Cadena 2019, Kindel 2019, Zhang 2019, Burg 2021, Willeke 2023 (V4) and Kay 2008 (human fMRI).

---

## Q1. CNN models of macaque V1 and the readout architectures they use

### Takeaway
On natural images in macaque V1, a frozen pretrained CNN layer (VGG-19 conv3_1) with a heavily regularized per-neuron linear readout matches or beats a CNN trained from scratch. Both explain about 50% of explainable variance, compared with about 46% for a Gabor filter bank and 16% for an LN model. The pretrained model holds its performance with 1/5 of the training data; the from-scratch model does not. The readouts in use form a ladder of increasing structural constraint: full dense ridge/GLM, then factorized space×feature (Klindt 2017), then Gaussian/point (Lurz 2021). This ladder maps directly onto the five readouts we compare.

### Cited Findings

**Cadena, Denfield, Walker, Gatys, Tolias, Bethge, Ecker 2019, PLoS Comput Biol 15(4):e1006897, doi:10.1371/journal.pcbi.1006897 [V]**
- **Data:** 2 awake fixating macaques, acute 32-channel linear probes in V1. 307 units recorded; 166 kept after requiring ≥15% stimulus-driven variance (Results says 262 pre-selection, which is internally inconsistent). Spike counts were taken 40–100 ms after onset. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Stimuli:** 1,450 grayscale ImageNet images plus 4 texture-synthesized versions of each, giving 7,250 images. Images were 2° in size with a circular mask, shown for 60 ms, 29 images per trial. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Metric:** FEV (fraction of explainable variance explained) = variance explained by the model ÷ (total variance − observation-noise variance). Noise variance is the across-image mean of the variance across repeats. The mean explainable/total ratio of included cells was 0.285. There is no separate split-half noise ceiling; the explainable variance is the ceiling. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Results (mean FEV):** LNP 16.3%; Gabor filter bank 45.6%; 1-layer data-driven CNN 34.5%; 3-layer data-driven CNN 49.8%; VGG-19 conv3_1 with dense readout 51.6%. With a factorized readout, VGG conv3_1 dropped to 45.5%. Performance peaked at conv3_1 (layer 5); layer 1 gave about 31%. Differences were significant by Wilcoxon test with Holm correction. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **VGG readout:** dense 10×10×256 + 1 = 25,601 parameters per neuron. Regularization combined L1 sparsity, a Laplacian spatial-smoothness penalty and group sparsity over feature maps. Removing the regularization sharply hurt performance, and sparsity mattered most. The data-driven CNN used a factorized space×feature readout with about 867 parameters per neuron. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Generalization:** training on any one stimulus type (original images or one texture class) generalized about equally to all types. The VGG model kept its performance with 1/5 of the data, while the data-driven CNN degraded. The authors locate the bottleneck in learning the shared feature space, not the readout. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Relevance to us:**
  - This is the closest justification for "pretrained frozen features + regularized linear readout" when data are scarce.
  - The dense readout beat the factorized one when the features were pretrained, but only with strong smoothness and sparsity priors.
  - Ridge on flattened features without spatial smoothness is the weakest version of this design.

**Kindel, Christensen, Zylberberg 2019, J Vision 19(4):29, doi:10.1167/19.4.29 (preprint arXiv:1706.06208) [V]**
- A CNN trained to predict 355 macaque V1 neurons responding to 270 circularly cropped natural images. It was more accurate than a library of baseline models. — [PMC6485988](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6485988/); [arXiv](https://arxiv.org/pdf/1706.06208)
- [M] The data are believed to come from Coen-Cagli, Kohn & Schwartz 2015 (anesthetized macaque, Utah array). The exact correlation values were not re-checked; see Gaps.
- **Relevance to us:** with only 270 stimuli, multi-output (shared) training across neurons was key. This is analogous to sharing a core across map pixels.

**Zhang, Lee, Li, Liu, Tang 2019, J Comput Neurosci 46(1):33–54, doi:10.1007/s10827-018-0687-7 (bioRxiv 10.1101/296301) [V]**
- **Data:** awake macaque V1, layers 2/3, two-photon imaging (Tang lab). Monkey A had 1,142 neurons and 9,500 stimuli (1,600 oriented-grating "OT" and 7,900 non-OT complex patterns). — [Springer](https://link.springer.com/doi/10.1007/s10827-018-0687-7); [bioRxiv](https://www.biorxiv.org/content/10.1101/296301.full.pdf)
- CNN models outperformed the baselines, and higher CNN layers (encoding complex patterns) outperformed lower ones. — [Springer](https://link.springer.com/doi/10.1007/s10827-018-0687-7)
- **Relevance to us:** this is the most relevant primate V1 dataset for **synthetic geometric/complex-pattern stimuli**, as opposed to natural images.
- The companion paper is Tang et al. 2018, Curr Biol, "Complex pattern selectivity in macaque primary visual cortex revealed by large-scale two-photon imaging", doi:10.1016/j.cub.2017.11.039 [M].

**Klindt, Ecker, Euler, Bethge 2017, NeurIPS, "Neural system identification for large populations separating what and where", arXiv:1711.02653 [M]**
- **Species:** mouse retina/V1 plus simulations.
- **Architecture:** a shared CNN core with a per-neuron **factorized readout**: a spatial mask (where, H×W) times feature weights (what, C). This cuts parameters from H·W·C to H·W + C per neuron, with L1 on both factors. [M]
- **Relevance to us:** this is the canonical source for our "factorized spatial×feature" readout. For a VSD map, each pixel (or a low-dimensional basis of pixels) gets a spatial mask over the feature map, which in effect learns retinotopy.

**Lurz, Bashiri, Willeke, … Tolias, Ecker, Sinz 2021, ICLR, "Generalization in data-driven models of primary visual cortex", bioRxiv 10.1101/2020.10.05.326256 [V]**
- **Species:** mouse V1, two-photon, thousands of neurons. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.10.05.326256v1)
- **Gaussian readout:** each neuron learns a 2D Gaussian over receptive-field position. Training samples from the Gaussian; testing uses its mean (a point readout), which exploits retinotopy. It uses up to two orders of magnitude fewer readout parameters than the factorized readout and gave +7% over the previous state of the art. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.10.05.326256v1)
- **Transfer:** a core trained on many animals beat single-animal training by 12% and beat a VGG16 ImageNet core by 33%. It reached equal performance with 40% of the data. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.10.05.326256v1)
- [M] Positions can also be predicted from cortical coordinates (shifter or "position network" via retinotopy). This mirrors fitting a VSD pixel → visual-field map.

**Sinz et al. 2018, NeurIPS, "Stimulus domain transfer in recurrent models for large scale cortical population prediction on video", bioRxiv 10.1101/452672 [M]**
- **Species:** mouse V1.
- Trained on natural movies and tested on noise and other domains. Transfer across stimulus domains was asymmetric: models trained on natural stimuli transferred better than the reverse. [M]
- **Relevance to us:** this is the key cautionary reference for natural→synthetic-shape transfer.

**Walker et al. 2019, Nat Neurosci, "Inception loops discover what excites neurons most using deep predictive models", doi:10.1038/s41593-019-0517-x [M]**
- **Species:** mouse V1.
- CNN encoder with a factorized readout, used to synthesize most exciting images (MEIs) and verify them in vivo.
- **Relevance to us:** out-of-distribution (OOD) stimuli can still be predicted when the model is good in-distribution, but that has to be verified experimentally.

**Ecker et al. 2019, ICLR, "A rotation-equivariant convolutional neural network model of primary visual cortex", arXiv:1809.10504 [M]**
- **Species:** mouse V1.
- A rotation-equivariant core with a factorized readout gives fewer parameters and organizes features by orientation.
- **Relevance to us:** equivariant cores give orientation pooling for free. This is useful when shapes vary mainly by contour orientation.

**Burg, Cadena, Denfield, Walker, Tolias, Bethge, Ecker 2021, PLoS Comput Biol, "Learning divisive normalization in primary visual cortex", doi:10.1371/journal.pcbi.1009028 [M]**
- **Species:** macaque V1, the Cadena 2019 data.
- An interpretable model with a learned divisive-normalization (DN) layer and a factorized/Gaussian-style readout. It approached the performance of a black-box CNN, and the learned normalization pools were orientation-specific. [M: exact numbers not re-checked]
- **Relevance to us:** this is the primate argument that a compact, mechanistic model (energy + normalization) can nearly match deep cores. It is a candidate classical baseline for VSD maps, where normalization (contrast gain) dominates responses.

**Ustyuzhaninov et al. [M]**
- 2020, ICLR, "Rotation-invariant clustering of neuronal responses in primary visual cortex" (mouse).
- 2022, bioRxiv, "Digital twin reveals combinatorial code of non-linear computations in the mouse primary visual cortex", doi:10.1101/2022.02.10.479884.
- Both are mouse studies using readout-weight clustering. They are of limited direct relevance.

**Willeke, Restivo, … Tolias 2023, bioRxiv, "Deep learning-driven characterization of single cell tuning in primate visual area V4 supports topological organization", doi:10.1101/2023.05.12.540591 (now an eLife reviewed preprint) [V]**
- **Species:** macaque **V4**, more than 1,200 neurons on linear probes.
- MEI synthesis with in vivo verification. Neighboring neurons share tuning (topographic organization). — [Stanford listing](https://neuroscience.stanford.edu/node/5059); [eLife RP 109875](https://elifesciences.org/reviewed-preprints/109875/reviews)
- The readout type was not confirmed this session. The related Cadena et al. 2024 V4 paper (PLoS CB, doi:10.1371/journal.pcbi.1012056 [M]) uses a **point readout**: features at a single location with a regularized linear map per neuron. — [PMC11115319](https://pmc.ncbi.nlm.nih.gov/articles/PMC11115319)

**Willeke et al. 2022, "The Sensorium competition on predicting large-scale mouse primary visual cortex activity", arXiv:2206.08666 [M]**
- **Species:** mouse.
- A standardized benchmark using Gaussian readouts, single-trial correlation and correlation-to-average/FEVE metrics.

**Antolík, Hofer, Bednar, Mrsic-Flogel 2016, PLoS Comput Biol, "Model constrained by visual hierarchy improves prediction of neural responses to natural scenes", doi:10.1371/journal.pcbi.1004927 [M]**
- **Species:** **mouse** V1, calcium imaging (not primate).
- "HSM": a small shared hidden layer constrained by the LGN→V1 hierarchy. It was trained on about 1,800 images (number from memory) and beat LN/regularized models.
- **Relevance to us:** an early small-data argument that a biologically constrained shared core beats per-unit models.

### Inferences
- Mapping our five readouts onto this literature:
  - **Ridge on flattened features** corresponds to Cadena's dense GLM readout without the smoothness and group-sparsity priors. Expect it to overfit with about 18 training stimuli, unless strong ridge or PCA is applied.
  - **Factorized readout** corresponds to Klindt 2017.
  - **Gaussian/point readout** corresponds to Lurz 2021.
  - **Low-rank** corresponds to reduced-rank regression, a shared "core-like" constraint across output pixels.
- With 19 stimuli, readout parameter count is the dominant concern. Under the Cadena result (pretrained frozen core beats a learned core when data are limited), freezing a pretrained backbone is the defensible choice.
- For VSD, a pixel's "receptive field" is set by cortical magnification and retinotopy, and it is spatially smooth across pixels. A point/Gaussian readout whose position is a smooth function of cortical coordinates (the Lurz position network) is therefore the most constrained and biologically motivated option. This is an inference, untested for VSD.

### Gaps
- No paper was found that applies a deep-network encoder with factorized or Gaussian readouts to **VSD or other mesoscale optical maps in macaque**. The search ("VSD imaging macaque V1 encoding model deep network") returned only classical gain-control and normalization models (see Q3). This appears to be a genuine gap and a possible novelty point.
- The exact Kindel 2019 correlation values and data source, the Burg 2021 numbers and the Willeke 2023 readout type were not verified this session.

---

## Q2. Classical models (energy, Gabor wavelet pyramid, HMAX) and classical-vs-CNN comparisons

### Takeaway
On natural images in macaque V1, a well-regularized Gabor filter bank (energy model) gets within a few points of the best CNNs (45.6% vs 49.8–51.6% FEV in Cadena 2019). The CNN advantage in V1 is real but modest. Kay 2008 shows that a Gabor wavelet pyramid with a linear readout can predict mesoscale (fMRI voxel) responses well enough to identify novel images. That makes it the natural classical baseline for map-level targets.

### Cited Findings
- **Adelson & Bergen 1985**, JOSA A 2(2):284, doi:10.1364/JOSAA.2.000284 [M]. Spatiotemporal energy model: quadrature-pair Gabors, squared and summed, giving a phase-invariant complex-cell response.
- **Cadena 2019 [V].** Gabor filter bank 45.6% FEV vs 3-layer CNN 49.8% vs VGG conv3_1 51.6% vs LNP 16.3%. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Kay, Naselaris, Prenger, Gallant 2008**, Nature 452:352–355, "Identifying natural images from human brain activity", doi:10.1038/nature06713 [M]. Human V1–V3 fMRI with a **Gabor wavelet pyramid + per-voxel linear readout**, trained on 1,750 images and tested on 120 novel images. It identified the novel images well above chance (e.g. about 92% for 120 images, subject S1; from memory).
  - **Relevance to us:** a mesoscale (voxel) target, a classical feature space and a held-out-stimulus test.
- **Naselaris, Kay, Nishimoto, Gallant 2011**, NeuroImage 56:400, "Encoding and decoding in fMRI", doi:10.1016/j.neuroimage.2010.07.073 [M]. The framework for linearizing feature spaces with ridge readouts and evaluating on held-out stimuli.
- **St-Yves & Naselaris 2018**, NeuroImage 180A:188–202, "The feature-weighted receptive field", doi:10.1016/j.neuroimage.2017.06.035 [V].
  - fwRF = a spatial Gaussian pooling field shared across feature maps (where) × per-map weights (what). It is effectively a factorized/Gaussian readout for **mesoscale voxels**.
  - Its complexity is independent of feature-map resolution. It can regress entire DNNs against the brain, and with Gabor features it recovers known receptive-field and spatial-frequency organization. — [PMC5886832](https://pmc.ncbi.nlm.nih.gov/articles/PMC5886832); [bioRxiv](https://www.biorxiv.org/content/early/2017/04/11/126318)
- **Dumoulin & Wandell 2008**, NeuroImage 39:647, "Population receptive field estimates in human visual cortex", doi:10.1016/j.neuroimage.2007.09.034 [M]. The pRF is a Gaussian point readout for a cortical location, the mesoscale ancestor of the Gaussian readout.
- **Kay, Winawer, Rokem, Mezer, Wandell 2013**, PLoS Comput Biol 9:e1003079, "A two-stage cascade model of BOLD responses in human visual cortex", doi:10.1371/journal.pcbi.1003079 [M].
  - Second-order contrast model with divisive normalization (V1→hV4).
  - Stimuli: **artificial** (gratings, noise patterns, **shapes/contours**), evaluated with cross-validation over stimuli against a noise ceiling.
  - **Highly analogous to us:** a mesoscale target, a small synthetic stimulus set and a classical cascade model.
- **Riesenhuber & Poggio 1999**, Nat Neurosci 2:1019, doi:10.1038/14819 [M], and **Serre, Oliva, Poggio 2007**, PNAS 104:6424, doi:10.1073/pnas.0700622104 [M]. HMAX: alternating S (template) and C (max-pooling) layers. Its S1/C1 layers are Gabor simple- and complex-cell analogues.
- **Vintch, Movshon, Simoncelli 2015**, J Neurosci 35:14829, "A convolutional subunit model for neuronal responses in macaque V1", doi:10.1523/JNEUROSCI.2815-13.2015 [M]. Macaque V1, a shared convolutional subunit, the precursor of the CNN-core idea. Cadena's 1-layer CNN (34.5%) resembles it structurally [V].
- **Rust, Schwartz, Movshon, Simoncelli 2005**, Neuron 46:945, doi:10.1016/j.neuron.2005.05.021 [M]. Spike-triggered covariance in macaque V1: multiple excitatory and suppressive subunits.
- **Carandini et al. 2005**, J Neurosci 25:10577, "Do we know what the early visual system does?", doi:10.1523/JNEUROSCI.3726-05.2005 [M]. Classical models explain a minority of V1 variance on natural stimuli.
- **Marques, Schrimpf, DiCarlo 2021**, bioRxiv 10.1101/2021.03.01.433495 [V].
  - Compared hundreds of models against 22 single-neuron properties of macaque V1 measured with classical (largely synthetic) stimuli.
  - Some CNNs match V1 property distributions, and a better V1 match correlates with behavioral alignment. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.03.01.433495v2.full-text)
  - Related [M]: Dapello et al. 2020 NeurIPS, VOneNet (a fixed Gabor front end on a CNN).

### Inferences
- For 19 small geometric shapes, a Gabor/energy pyramid with normalization is not obviously worse than a deep core. In V1 the classical-vs-CNN gap is about 5 FEV points on natural images (Cadena), and it may be smaller for simple high-contrast shapes whose V1 response is dominated by local contrast/edge energy.
- Including a Gabor-energy (+ normalization) feature space as one "feature" option under each readout would separate feature effects from readout effects.

### Gaps
- No direct classical-vs-CNN comparison was found for **mesoscale V1 maps evoked by simple shapes** in primate.
- The Kay 2008 identification percentages are from memory.

---

## Q3. Noise ceilings and metrics; pitfalls with few stimuli

### Takeaway
Report a bias-corrected fraction of explainable variance. Candidates are Pospisil & Bair's r²_ER, Schoppe's CCnorm, or FEVE with noise variance estimated from repeats. Also report an explicit split-half (Spearman-Brown) or analytic noise ceiling.

With few stimuli, both the ceiling and the normalized score are very noisy. Normalized scores can exceed 1 or be strongly biased, and confidence intervals can span [0,1]. Bootstrap over stimuli and trials, and report the raw and normalized scores together.

### Cited Findings
- **Pospisil & Bair 2021**, PLoS Comput Biol 17(8):e1009212, "The unbiased estimation of the fraction of variance explained by a model", doi:10.1371/journal.pcbi.1009212 [V].
  - Defines r²_ER: the fraction of variance of the **expected** response explained by the model. The noise contribution is subtracted from both numerator and denominator.
  - Their estimator outperformed prior ones, and some common methods **substantially overestimate** fit.
  - In many datasets the confidence intervals cover the whole [0,1] range. Up to about 40% of some state-of-the-art recordings fail a liberal SNR criterion, so they recommend reporting SNR.
  - Code: github deanpospisil/er_… — [PMC8367013](https://pmc.ncbi.nlm.nih.gov/articles/PMC8367013); [search summary of abstract](https://doaj.org/article/4217079778f2440a98e5cedb15d03483)
- **Schoppe, Harper, Willmore, King, Schnupp 2016**, Front Comput Neurosci 10:10, "Measuring the performance of neural models", doi:10.3389/fncom.2016.00010 [V].
  - Compares Signal Power Explained (SPE; Sahani & Linden) with the normalized correlation coefficient CCnorm.
  - SPE has no lower bound and can be negative even for good models. CCnorm is effectively bounded in [−1, 1].
  - Provides a direct closed-form CCnorm estimator, replacing resampling, and recommends CCnorm. — [Frontiers](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2016.00010/full)
- **Hsu, Borst, Theunissen 2004**, Network 15(2):91–109, "Quantifying variability in neural responses and its application for the validation of model predictions", doi:10.1088/0954-898X_15_2_002 [M].
  - CC_max is estimated from split-half correlations over trial subsets and extrapolated to infinite trials. The model's CC divided by CC_max gives a normalized correlation.
  - This is the precursor to Schoppe's CCnorm.
- **Sahani & Linden 2003**, NeurIPS 15, "How linear are auditory cortical responses?" [M]. Signal power / explainable variance decomposition (signal vs noise power from repeats).
- **Spearman-Brown** correction of split-half reliability: r_full = 2r_half / (1 + r_half). Classical references are Spearman 1910 and Brown 1910, Br J Psychol 3 [M].
- **Lage-Castellanos, Valente, Formisano, De Martino 2019**, PLoS Comput Biol 15(3):e1006397, "Methods for computing the maximum performance of computational models of fMRI responses", doi:10.1371/journal.pcbi.1006397 [V].
  - Contrasts split-half and Monte Carlo noise ceilings, which make different assumptions.
  - Derives an **analytical** noise ceiling that matches Monte Carlo without simulation or data splitting.
  - A previously used parametric estimate **overestimates** the ceiling.
  - Also discusses the interaction between regularization and model complexity. Validated on 7T fMRI.
  - Defines the "test-data noise ceiling": the expected performance of the true model given noise in the test data. — [PMC6426260](https://pmc.ncbi.nlm.nih.gov/articles/PMC6426260); [bioRxiv](https://www.biorxiv.org/content/10.1101/377101.full.pdf)
- **Kay, Rokem, Winawer, Dougherty, Wandell 2013**, Front Neurosci 7:247, "GLMdenoise", doi:10.3389/fnins.2013.00247 [M]. Denoising and cross-validated R² for fMRI GLMs.
- **Allen et al. 2022 (NSD)**, Nat Neurosci 25:116, doi:10.1038/s41593-021-00962-x [M].
  - Noise ceiling: ncsnr = sqrt(signal var) / sqrt(noise var), with signal var = total − noise. NC = 100 · ncsnr² / (ncsnr² + 1/n), where n is the number of trials averaged.
  - **Directly usable for trial-averaged VSD pixels:** compute it per pixel with n = trials per condition.
- **Cadena 2019 FEV [V].** FEV = (var explained) ÷ (total var − mean repeat-noise var), with a cell-inclusion criterion of explainable/total ≥ 0.15. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **David & Gallant 2005**, Network 16:239, "Predicting neuronal responses during natural vision", doi:10.1080/09548980500464030 [M]. Extrapolates the prediction correlation to infinite trials to correct for noise.
- **Schütt, Kipnis, Diedrichsen, Kriegeskorte 2023**, eLife 12:e82566, "Statistical inference on representational geometries", doi:10.7554/eLife.82566 [M].
  - Bootstrap over **both stimuli and subjects/trials** to generalize to new stimuli.
  - Cross-validated noise ceilings have lower and upper bounds.
  - **Relevance to us:** with 19 stimuli, inference to the stimulus population requires stimulus-bootstrap.

### Inferences (pitfalls specific to our setup)
- **Leave-one-stimulus-out (LOSO) correlation across stimuli is ill-posed per pixel.** With LOSO each fold predicts a single map. "Across-stimulus" r per pixel has to be computed by pooling the 19 held-out predictions; with n = 19, the SE of r is about 0.2. Reporting within-map spatial r, comparing the predicted vs observed map for each held-out stimulus, is better posed and is the norm in VSD work (see Q5).
- **The noise ceiling must be computed with the same statistic and the same n.**
  - For spatial r per stimulus: split trials into halves, correlate the two half-mean maps, apply Spearman-Brown, and use as the ceiling sqrt of the reliability. The model-to-mean-map correlation is bounded by about sqrt(r_SB) (Hsu 2004 logic).
  - For across-stimulus r per pixel: use the NSD-style ncsnr with n = trials averaged.
- **Shared, stimulus-independent spatial structure inflates spatial r.** Vasculature residuals, the mean evoked blob and the fit mask all contribute. Subtract the across-stimulus mean map, or report the "fair intercept" baseline (predicting the training-set mean map). Then normalize **the increment over that baseline** by the ceiling. This is consistent with the Pospisil & Bair warning that naive estimators overestimate fit.
- **Normalized scores above 1** can occur with few stimuli because the ceiling is noisy. Use r²_ER or CCnorm, which are bias-corrected, and bootstrap over stimuli for CIs (Schütt 2023).
- **Hyperparameters (ridge λ, rank) must be selected inside each LOSO fold** (nested CV). Lage-Castellanos note the regularization × complexity interaction.

### Gaps
- No published noise-ceiling method was found that was designed specifically for VSD maps with spatially correlated noise. All estimators above assume independent noise across trials, and spatial noise correlation affects map-wise r ceilings.
- Formulas for Hsu 2004, NSD and Sahani & Linden are given from memory.

---

## Q4. Small-data generalization to novel stimuli; transfer; regularization

### Takeaway
The evidence favors three choices for 19 conditions:
1. **Frozen pretrained features** (Cadena: VGG robust to 5× less data; Lurz: transferred cores reach equal performance with 40% of data).
2. **A maximally constrained readout**: Gaussian/point or fwRF-style factorized, with smoothness and sparsity priors.
3. **Explicit testing on held-out stimuli.**

Domain shift (natural→synthetic) can be asymmetric, and synthetic or OOD predictions need explicit validation.

### Cited Findings
- **Cadena 2019 [V].** VGG-based GLM maintained performance with 1/5 of the data, while the data-driven CNN dropped. Cross-stimulus-type training (natural vs textures) generalized about equally. Removing sparsity and smoothness priors sharply hurt. — [PLoS CB](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006897)
- **Lurz 2021 [V].** Gaussian readout cuts readout parameters about 100×. Multi-animal cores transfer, giving +12% vs a single animal and +33% vs VGG16, with equal performance at 40% of the data. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.10.05.326256v1)
- **St-Yves & Naselaris 2018 [V].** fwRF complexity is independent of feature-map resolution, which suits voxel/pixel-level mesoscale targets with limited data. — [PMC5886832](https://pmc.ncbi.nlm.nih.gov/articles/PMC5886832)
- **Kay 2008 [M].** Gabor pyramid + linear readout generalizes to novel images at voxel level.
- **Sinz 2018 [M].** Stimulus-domain transfer is asymmetric (natural movies → noise vs the reverse).
- **Zhang 2019 [V].** CNN features fit macaque V1 responses to thousands of synthetic complex patterns, so pretrained CNN features are not restricted to natural images. — [Springer](https://link.springer.com/doi/10.1007/s10827-018-0687-7)
- **Bashivan, Kar, DiCarlo 2019**, Science 364:eaav9436, "Neural population control via deep image synthesis", doi:10.1126/science.aav9436 [M]. Macaque V4 encoders fit on natural images predicted responses to synthesized, OOD images, but with reduced accuracy. This is the standard primate OOD test.
- **Walker 2019 [M]** and **Willeke 2023 [V]**. MEIs (OOD by construction) verified in vivo, which supports some OOD generalization of CNN encoders.
- **Reduced-rank regression** (Izenman 1975, J Multivar Anal 5:248, doi:10.1016/0047-259X(75)90042-1 [M]) is the statistical basis for the low-rank readout: a shared low-dimensional bottleneck across outputs.
  - [M] Semedo et al. 2019, Neuron, "Cortical areas interact through a communication subspace", doi:10.1016/j.neuron.2019.01.026, uses RRR for macaque V1→V2 populations.

### Inferences
- With 18 training stimuli per fold, any readout with more than about 18 effective degrees of freedom per pixel is under-determined without priors. Expected ordering by constraint:
  1. Gaussian/point (about 2 position + C feature weights, or shared feature weights)
  2. Factorized
  3. Low-rank
  4. Flattened ridge, which relies entirely on λ
- Sharing parameters across pixels is the key lever: one feature-weight vector shared across all pixels, plus per-pixel position. This mirrors how a multi-neuron shared core succeeds where single-neuron fits fail (Kindel, Klindt, Lurz).
- LOSO with geometric shapes and letters tests **compositional generalization**: does a held-out shape's map follow from its local edge/orientation content? That favors local, retinotopically pinned features (early CNN or Gabor layers) over global, deep-layer features.
- In Cadena, V1 performance peaked at a mid layer (conv3_1). For tiny shapes at the fovea, the best layer may be earlier, so a per-layer sweep inside nested CV is advisable.

### Gaps
- No paper was found evaluating encoders on **≤ 20 stimuli with leave-one-stimulus-out** in primate V1 at mesoscale. The nearest analogues are Kay 2013 (cascade model, artificial stimuli, fMRI) and the VSD studies in Q5.
- Bashivan 2019 OOD accuracy numbers were not verified.

---

## Q5. Shape/contour-specific V1/V4 encoding relevant to geometric shapes and VSD

### Takeaway
For simple shapes, V1 population (VSD) responses are dominated by:
- local edge/contrast energy, with edge responses larger than surface-interior responses;
- figure-ground and contour-integration modulation that arrives later in time.

V4 encodes boundary curvature in object-centered coordinates. A feedforward local-feature model will likely capture the early VSD response but miss the late figure-ground component.

### Cited Findings
- **Pasupathy & Connor 2001**, J Neurophysiol 86:2505, "Shape representation in area V4: position-specific tuning for boundary conformation", doi:10.1152/jn.2001.86.5.2505 [M]. V4 tuning to curvature × angular position, studied with a parametric set of 2D shapes.
- **Pasupathy & Connor 2002**, Nat Neurosci 5:1332, "Population coding of shape in area V4", doi:10.1038/nn972 [M; DOI suffix uncertain].
- **Popovkina, Bair, Pasupathy 2019**, J Neurophysiol, "Modeling diverse responses to filled and outline shapes in macaque V4" [title and DOI **unverified**]. Its existence is supported by citations in Zamarashkina, Popovkina & Pasupathy 2020, J Neurophysiol 123(6):2311, doi:10.1152/jn.00586.2019 [V], which reports diverse V4 responses to filled vs outlined shapes. — [PMC7311726](https://pmc.ncbi.nlm.nih.gov/articles/PMC7311726); [UW dissertation](https://digital.lib.washington.edu/researchworks/items/ffeb7d3b-89ff-4702-921b-427a5ad4b02c)
- **Pospisil, Pasupathy, Bair 2018**, eLife 7:e38242, "'Artiphysiology' reveals V4-like shape tuning in a deep network trained for image classification", doi:10.7554/eLife.38242 [M]. AlexNet units show V4-like curvature/position tuning with translation invariance.
  - **Relevance to us:** CNN features carry shape-boundary information for simple silhouettes.
- **Tang et al. 2018**, Curr Biol 28:38, doi:10.1016/j.cub.2017.11.039 [M]. A large fraction of awake macaque V1 L2/3 neurons prefer complex patterns (corners, curvature) over gratings. Two-photon, with large synthetic pattern sets. Modeled by Zhang 2019 [V].
- **Contour integration models:**
  - Field, Hayes, Hess 1993, Vision Res 33:173, "association field", doi:10.1016/0042-6989(93)90156-Q [M].
  - Li 1998, Neural Comput 10:903, "A neural model of contour integration in the primary visual cortex", doi:10.1162/089976698300017557 [M].
  - Li, Piëch, Gilbert 2006, Neuron 50:951, "Contour saliency in primary visual cortex", doi:10.1016/j.neuron.2006.04.035 [M].
- **VSD in macaque V1 with shapes and contours (Slovin lab):**
  - Gilad, Meirovithz, Slovin 2013, Neuron 78:389, "Population responses to contour integration: early encoding of discrete elements and late perceptual grouping", doi:10.1016/j.neuron.2013.02.013 [M; DOI unverified]. In V1, VSD responses to the contour (figure) were enhanced while the noisy background was suppressed. — [HUJI CRIS](https://cris.huji.ac.il/en/publications/population-responses-to-contour-integration-early-encoding-of-dis/)
  - Gilad & Slovin 2015 (J Neurosci [M]) found V1 encodes different figures at different response amplitudes. — [HUJI CRIS](https://cris.huji.ac.il/en/publications/population-responses-in-v1-encode-different-figures-by-response-a/)
  - Zurawel, Ayzenshtat, Zweig, Shapley, Slovin 2014, J Neurosci 34:14254 [M], "A contrast and surface code explains complex responses to black and white stimuli in V1". For uniform black and white squares, the VSD response at the **edges was much larger than at the center**. — [search summary of PMC/HUJI records](https://pmc.ncbi.nlm.nih.gov/articles/PMC6608387)
  - Zurawel et al. 2016 [unverified] used an **inverse model** to reconstruct shape contours from V1 VSD maps.
  - Figure-ground modulation survives fixational saccades (PubMed 24573283).
  - These records were found through a search summary; exact bibliographic details need confirmation.
- **Seidemann lab VSD (macaque V1):**
  - Michel, Chen, Geisler, Seidemann 2013, Nat Neurosci 16:1477, "An illusion predicted by V1 population activity implicates cortical topography in shape perception", doi:10.1038/nn.3517 [M]. A retinotopic forward model (stimulus → cortical map via the log-polar/magnification transform) predicts V1 VSD maps for shapes.
  - **This is the closest classical "image → VSD map" forward model.**
  - Zhou, Whitmire, Chen, Seidemann 2023, bioRxiv 10.1101/2023.01.30.525700 [V]. A delayed normalization model captures VSDI (awake macaque V1) and GCaMP dynamics. VSDI was near-additive in time, unlike human fMRI/ECoG. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.01.30.525700v1)
  - Seidemann-lab gain-control (PGC) models of VSDI dynamics were also surfaced. — [PMC3378408](https://pmc.ncbi.nlm.nih.gov/articles/PMC3378408)
  - A 2012 VSDI study (PubMed 23035105) used natural images with a simple luminance + contrast model to predict V1 VSD maps, scored by **spatial correlation** with observed maps. Citation details were not retrievable because the PubMed page was blocked, so they are unverified. — [PubMed 23035105](https://pubmed.ncbi.nlm.nih.gov/23035105/)

### Inferences
- The VSD literature already uses (a) retinotopic forward models plus contrast/edge energy and (b) spatial correlation between predicted and observed maps as the metric. A Gabor-energy + retinotopic-warp + normalization model is therefore the domain-appropriate classical baseline for our readout comparison.
- The edge > interior finding (Zurawel 2014) implies that features must be edge-sensitive (contrast energy), not luminance. Early CNN layers and Gabor energy satisfy this.
- Late figure-ground and contour-grouping components (Gilad 2013) are not predicted by feedforward image features. Restricting the target time window to the early response, or modeling the time windows separately, would make the noise-ceiling comparison fair.

### Gaps
- No primate study was found fitting CNN-feature encoders to VSD maps for shapes and letters. This is a gap and a novelty opportunity.
- The Popovkina 2019 exact citation, the Zurawel 2016 inverse-model paper, the PubMed 23035105 citation and the Gilad 2013 DOI all need verification.
