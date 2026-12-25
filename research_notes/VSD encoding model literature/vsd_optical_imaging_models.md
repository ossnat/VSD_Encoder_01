# Models that predict stimulus-evoked VSD / mesoscale optical imaging maps in primate visual cortex

Scope: primate V1/V2/V4 voltage-sensitive-dye (VSD), intrinsic-signal (ISOI) and widefield calcium/GCaMP imaging. Each entry gives what was measured, the stimuli, the stimulus-to-map model (if any), how it was evaluated, and how it differs from an image-computable encoding model (generic image features → pixel-wise map, fit by regression and tested on held-out stimuli).

Search record (December 2026): PubMed E-utilities author queries (Slovin H[au], all records; Seidemann E[au] AND imaging/population terms; Chavane F[au] AND VSD/V1/wave terms; Grinvald A[au] AND macaque VSD terms; Tang S[au] AND Lee TS[au] AND V4); PubMed topic queries ("voltage-sensitive dye" AND deep learning/CNN/encoding model; optical/widefield imaging AND deep/convolutional network AND macaque/marmoset/monkey AND visual cortex; marmoset widefield calcium visual cortex; ISOI AND encoding model/deep network AND macaque); Crossref title lookups; web searches (Google-style) for CNN/encoding models of VSD maps, deep nets predicting ISOI/widefield maps, and foundation models for widefield/voltage imaging. PubMed abstracts were read for every entry marked with a PMID. Full texts were NOT read (PMC returned a CAPTCHA; Europe PMC fetch failed), so method details beyond the abstracts are marked [unverified].

Name correction: the Bar-Ilan VSD lab PI is **Hamutal Slovin** (PubMed "Slovin H"), not "Hadar Slovin". "Hadar" appears to be **Hadar Edelman-Klapper**, a lab member (Oz et al. 2023; Dennis et al. 2025). Verified co-authors: Ariel Gilad, Inbal Ayzenshtat, Elhanan Meirovithz, Guy Zurawel, Shay Zweig, Shany Nivinsky Margalit (indexed as "Margalit SN" or "Nivinsky Margalit S"), Yarden Nativ, Roy Oz, Tal Bouhnik, Ido Dennis, Ella Ben Yehoshua. **"Ayelet …" and "Lilach Gonen" did not appear as co-authors on any Slovin PubMed record** (an "A. Leshem" appears on Gilad et al. 2012, but no first name is given).

---

## Q1. Has anyone built an image-computable encoding model (CNN or Gabor/energy features → pixel-wise map) for VSD or intrinsic-signal maps in primate cortex?

### Takeaway
I found **no published image-computable (CNN or Gabor-pyramid, regression-fit, held-out-stimulus-evaluated) encoding model of VSD maps or intrinsic-signal maps** in any primate. The nearest prior work is in **widefield GCaMP imaging of macaque V4** (Tang / T.S. Lee groups, 2024–2026): a deep-learning "digital twin" that maps natural images to a per-pixel response map at about 90–100 µm. For VSD specifically, the closest work consists of hand-built, low-parameter forward models of V1 maps: luminance/contrast plus a retinotopic transform (Slovin lab), and receptive-field/contrast gain control plus retinotopy (Seidemann/Geisler). These use few or no image features learned from data, and none is evaluated leave-one-stimulus-out against noise ceilings.

### Cited Findings
- **Wang T, Lee TS, Yao H, Hong J, Li Y, Jiang H, Andolina IM, Tang S (2024). "Large-scale calcium imaging reveals a systematic V4 map for encoding natural scenes." Nat Commun 15:6401. DOI 10.1038/s41467-024-50821-z (PMID 39080309).**
  - What was measured and stimuli: widefield calcium imaging of macaque V4 during viewing of "tens of thousands of natural images".
  - Model: a "deep-learning digital twin of V4" that maps natural-image preferences of the population at 100-µm scale.
  - Evaluation: predictions were validated with additional widefield imaging and with two-photon imaging. Feature attribution places the domains on a continuum from localized shape features to dispersed surface features.
  - Relation to our approach: this is the clearest existing **image → pixel-wise mesoscale optical map** encoding model in a primate. It differs from ours in modality (GCaMP rather than VSD), area (V4 rather than V1), stimulus set (natural images, roughly 10^4 of them, rather than fewer than 100 geometric shapes) and model (an end-to-end trained CNN rather than ridge regression on fixed features). — [PubMed](https://pubmed.ncbi.nlm.nih.gov/39080309/); [Nature](https://www.nature.com/articles/s41467-024-50821-z)
  - **Unverified:** architecture details, the train/test split, and prediction-accuracy and noise-ceiling numbers; the full text could not be retrieved.
- **Bian Y, Wang T, Tang S, Lee TS (2025). "Integrative characterization of the topography of V4 neural codes using deep learning approaches." arXiv:2511.22050.**
  - Uses V4 digital twins fit to the same widefield data.
  - Per the HTML text, the model takes a 100×100 RGB image and returns a normalized per-pixel ("neural pixel") response map. Signals are binned into 90×90 µm pixels (the text also says 100×100 µm in places).
  - The CNN is built in three stages: a teacher model transferred from a generic vision backbone, distillation into a compact student, then fine-tuning on the neural data.
  - It probes 2D contour shapes, 3D shape, texture and flat surfaces, and finds shape-preferring and texture/surface-preferring pixels clustered in separate domains.
  - No accuracy metrics appear in the parts read. — [arXiv abs](https://arxiv.org/abs/2511.22050); [HTML](https://arxiv.org/html/2511.22050)
- **Jiang D, Wang T, Bian Y, Tang S, Lee TS (2026). "Computational constraints underlying shape and texture functional domain organization in macaque V4." Cereb Cortex 36. DOI 10.1093/cercor/bhaf345 (PMID 41701643).**
  - Uses "digital twins of V4 constructed from a large-scale wide-field imaging dataset".
  - Finds that V4 columns are more balanced between shape and texture than ImageNet CNNs, which show a texture bias.
  - Finds that feature-similarity plus retinotopy constraints explain the organization of the map. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/41701643/)
- **Ayzenshtat I, Gilad A, Zurawel G, Slovin H (2012). "Population response to natural images in the primary visual cortex encodes local stimulus attributes and perceptual processing." J Neurosci 32:13971–86. DOI 10.1523/JNEUROSCI.1596-12.2012.**
  - What was measured and stimuli: VSD in behaving macaque V1 with natural images (faces and scrambled faces) during a discrimination task.
  - Model: "a simple encoding model to compute a continuous map of the expected neural response based on local attributes of the stimulus (luminance and contrast), followed by an analytical retinotopic transformation".
  - Evaluation: spatial correlation between the expected and observed maps. The early response correlated highly with local luminance and discriminated stimuli on single trials. The late response correlated less, was confined to central face regions and tracked the animal's perceptual report.
  - Relation to our approach: this is **the closest Slovin-lab precedent to our project**. It predicts a VSD map from image features. However, the features are two hand-chosen local attributes, nothing is fit by regression to features, and there is no held-out-stimulus evaluation or noise ceiling. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/23035105/)
- **Michel MM, Chen Y, Geisler WS, Seidemann E (2013). "An illusion predicted by V1 population activity implicates cortical topography in shape perception." Nat Neurosci 16:1477–83. DOI 10.1038/nn.3517.**
  - "We used a computational model to design visual stimuli that had the same physical shape, but were predicted to elicit variable V1 response spread. We confirmed these predictions with VSDI."
  - This is a forward stimulus → V1-map model used **prospectively to design stimuli** for shape stimuli. It is image-computable in principle but low-parameter, not learned features. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/24036915/)
  - **Unverified:** the model internals (believed to be RF filtering plus contrast gain control plus retinotopic projection).
- **Search for VSD × deep learning / CNN / encoding model** (PubMed, December 2026) returned only off-target items:
  - cardiac optical-mapping CNNs, such as a Frontiers in Physiology 2021 phase-map CNN (DOI 10.3389/fphys.2021.782176);
  - an inverse (decoder) direction study: Yamada K et al. (2026), "A Machine Learning-Based Decoder Framework for the Cortical Voltage-Sensitive Dye Responses to Retinal Neuromorphic Microstimulation", Bioengineering 13, DOI 10.3390/bioengineering13020231, which is a simulation-only decoder.
  - No primate VSD encoding CNN appeared. — [Frontiers](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2021.782176/pdf); [PubMed 41749770](https://pubmed.ncbi.nlm.nih.gov/41749770/)
- The ISOI search (encoding model / deep network AND macaque) returned **no image-computable ISOI map model**. Results were classical domain-mapping studies, for example An X et al. (2012), J Neurosci 32:13363, DOI 10.1523/JNEUROSCI.1900-12.2012, on motion domains in V1/V2/V4, and a 2008 SVM decoding paper (Xiao et al., Neural Netw 21:341, DOI 10.1016/j.neunet.2007.12.022). — [PubMed search results, as listed]
- Nearest analog in another modality (context only): Kay KN, Winawer J, Rokem A, Mezer A, Wandell BA (2013), "A two-stage cascade model of BOLD responses in human visual cortex", PLoS Comput Biol, DOI 10.1371/journal.pcbi.1003079 (verified on Crossref). Also Kay, Naselaris, Prenger, Gallant (2008), Nature, DOI 10.1038/nature06713. These are image-computable fMRI voxel models with Gabor/energy front ends, the template our project borrows. — [Crossref](https://doi.org/10.1371/journal.pcbi.1003079); [Crossref](https://doi.org/10.1038/nature06713)

### Inferences
- **What appears to be new in our project:** an image-computable, regression-fit encoding model (CNN or Gabor-pyramid features → pixel-wise VSD map), evaluated leave-one-stimulus-out against noise ceilings, in **macaque V1 VSD**. This appears to be a genuine gap. The defensible claim is "first image-computable encoding model of VSD maps in primate", with the Tang/Lee widefield-GCaMP V4 digital twin as the closest prior example of image → mesoscale-pixel prediction.
- Ayzenshtat et al. 2012 and Zurawel et al. 2014 (Q2) are the natural **baselines** to reproduce: a luminance/contrast map warped by a retinotopic transform. Beating them would be a meaningful result.

### Gaps
- Exact architecture, readout and accuracy (noise-ceiling-normalized r) of Wang et al. 2024 could not be extracted because the full text was blocked.
- Google Scholar and bioRxiv full-text searches were not run directly. A conference-only (SfN/VSS/Cosyne) VSD-CNN abstract could exist and was not found.

---

## Q2. Slovin lab VSD papers: stimuli and the stimulus→map models they used

### Takeaway
The Slovin lab (Bar-Ilan) has a large VSD literature on V1 (sometimes V1, V2 and V4 together) in fixating or behaving macaques. Topics include contextual effects, natural images, contour integration, figure-ground, surfaces and color, shape contours, microsaccades, masking and microstimulation. Explicit forward models appear in three papers:
- Ayzenshtat et al. 2012: luminance/contrast plus an analytical retinotopic transform.
- Zurawel et al. 2014: a local contrast + luminance-modulation + center-surround model.
- Zurawel et al. 2016: a bottom-up forward model built from known cortical properties, inverted to reconstruct shape contours.

The rest use retinotopic ROIs (figure vs. background, edge vs. center), decoders or classifiers, and time-course analyses rather than predictive maps.

### Cited Findings (all VSD, macaque, from PubMed records and abstracts)
- **Slovin H, Arieli A, Hildesheim R, Grinvald A (2002).** J Neurophysiol 88:3421–38. DOI 10.1152/jn.00194.2002. Founding method for long-term VSD in behaving monkeys (V1/V2). — [J Neurophysiol](https://journals.physiology.org/doi/full/10.1152/jn.00194.2002)
- **Meirovithz E, Ayzenshtat I, Bonneh YS, Itzhack R, Werner-Reiss U, Slovin H (2010).** "Population response to contextual influences in the primary visual cortex." Cereb Cortex 20:1293–304. DOI 10.1093/cercor/bhp191. Contextual (center/flanker) effects. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/19759123/)
- **Ayzenshtat I, Meirovithz E, Edelman H, Werner-Reiss U, Bienenstock E, Abeles M, Slovin H (2010).** "Precise spatiotemporal patterns among visual cortical areas…" J Neurosci 30:11232–45. DOI 10.1523/JNEUROSCI.5177-09.2010. Simultaneous V1/V2/V4. — [J Neurosci](https://www.jneurosci.org/content/30/33/11232)
- **Ayzenshtat et al. (2012)**, J Neurosci 32:13971 (natural images). See Q1: a luminance/contrast encoding model plus an analytical retinotopic transform, evaluated by spatial correlation. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/23035105/)
  - **Unverified:** the specific transform (likely a Schwartz-type log-polar/complex-log mapping).
- **Meirovithz E, Ayzenshtat I, Werner-Reiss U, Shamir I, Slovin H (2012).** "Spatiotemporal effects of microsaccades on population activity…" Cereb Cortex 22:294–307. DOI 10.1093/cercor/bhr102. — [PubMed list](https://pubmed.ncbi.nlm.nih.gov/21653284/)
- **Gilad A, Meirovithz E, Leshem A, Arieli A, Slovin H (2012).** "Collinear stimuli induce local and cross-areal coherence…" PLoS One 7:e49391. DOI 10.1371/journal.pone.0049391. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/23185325/)
- **Gilad A, Meirovithz E, Slovin H (2013).** "Population responses to contour integration: early encoding of discrete elements and late perceptual grouping." Neuron 78:389–402. DOI 10.1016/j.neuron.2013.02.013. Gabor-element contours in noise; ROI and time-course analysis. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/23622069/)
- **Gilad A, Pesoa Y, Ayzenshtat I, Slovin H (2014).** "Figure-ground processing during fixational saccades in V1…" J Neurosci 34:3247–52. DOI 10.1523/JNEUROSCI.4375-13.2014. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/24573283/)
- **Zurawel G, Ayzenshtat I, Zweig S, Shapley R, Slovin H (2014).** "A contrast and surface code explains complex responses to black and white stimuli in V1." J Neurosci 34:14388–402. DOI 10.1523/JNEUROSCI.0848-14.2014.
  - Stimuli: black and white squares.
  - Observed maps: edge-enhanced, with black responses stronger than white.
  - Model: "local contrast, local luminance temporal modulations in the black and white directions, and cortical center-surround interactions" explains "the observed population activity patterns in detail", including the spatial modulations along edges and corners via surround suppression.
  - This is **the most mechanistic stimulus→VSD-map model for simple geometric shapes**, directly relevant to our stimuli. It is hand-specified, not regression-fit to generic features. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/25339751/)
- **Gilad A, Slovin H (2015).** "Population responses in V1 encode different figures by response amplitude." J Neurosci 35:6335–49. DOI 10.1523/JNEUROSCI.0971-14.2015. Two bars, separate vs. connected. A late (~200 ms) enhancement/suppression code; no forward model. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6605218)
- **Zweig S, Zurawel G, Shapley R, Slovin H (2015).** "Representation of Color Surfaces in V1: Edge Enhancement and Unfilled Holes." J Neurosci 35:12103–15. DOI 10.1523/JNEUROSCI.1334-15.2015.
  - Stimuli: chromatic and achromatic squares, 0.5°–8°.
  - Responses were edge-enhanced. Achromatic centers partly "fill in" late; color centers do not. — [J Neurosci](https://www.jneurosci.org/content/35/35/12103)
- **Zurawel G, Shamir I, Slovin H (2016).** "Reconstruction of shape contours from V1 activity at high resolution." NeuroImage 125:1005–12. DOI 10.1016/j.neuroimage.2015.10.072.
  - Stimuli: various shapes.
  - Model: "A simplified bottom-up model was constructed based on known cortical properties and without an image prior. Contours were reconstructed from single trials, in sub-degree resolution by applying the inverse model."
  - This is a **forward model inverted for decoding**, the inverse of our direction. It is the key paper to compare against for geometric stimuli. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/26518630/)
- **Gilad A, Oz R, Slovin H (2017).** "Uncovering the Spatial Profile of Contour Integration from Fixational Saccades…" Cereb Cortex 27:5261–73. DOI 10.1093/cercor/bhw305. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/28334181/)
- **Ben Yehoshua E, Slovin H (2022).** "Different patterns of visual processing for shapes in V1 of mouse and monkey." bioRxiv, DOI 10.1101/2022.03.31.486346. Reports that monkeys rely more on a topographic code for shape contours. Journal publication not found. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.03.31.486346v1)
- **Margalit SN, Golomb NG, Tsur O, Ben Yehoshua E, Raz A, Slovin H (2022).** Cereb Cortex 32:5512–29. DOI 10.1093/cercor/bhac031 (isoflurane, VSD). — PubMed 35169840
- **Oz R, Edelman-Klapper H, Nivinsky-Margalit S, Slovin H (2023).** "Microstimulation in the primary visual cortex: activity patterns and their relation to visual responses and evoked saccades." Cereb Cortex 33:5192–209. DOI 10.1093/cercor/bhac409. — PubMed 36300613
- **Nivinsky Margalit S, Slovin H (2023).** Sci Rep 13:12689. DOI 10.1038/s41598-023-39808-w (optostimulation vs. electrical microstimulation). — [Nature](https://www.nature.com/articles/s41598-023-39808-w)
- **Nivinsky Margalit S, Slovin H (2024).** "Encoding luminance surfaces in the visual cortex of mice and monkeys: difference in responses to edge and center." Cereb Cortex 34. DOI 10.1093/cercor/bhae165. In monkeys the response is edge-dominated with a "hole" in the center; mice tend toward center-dominance. — PubMed 38652553
- **Nativ Y, Bouhnik T, Slovin H (2025).** "The Effect of Microsaccades in the Primary Visual Cortex: Increased Synchronization in the Fovea during a Two-Phase Response Modulation." J Neurosci 45. DOI 10.1523/JNEUROSCI.1547-24.2025. — PubMed 39933933
- **Bouhnik T, Korch O, Slovin H (2025).** "Pre-microsaccadic Modulation in Foveal V1…" J Neurosci 45. DOI 10.1523/JNEUROSCI.2448-24.2025. — PubMed 40571412
- **Dennis I, Edelman-Klapper H, Raveh GG, Bar-Shira O, Margalit SN, Slovin H (2025).** "Population responses in V1 encodes stimulus visibility in backward masking." iScience 28:113814. DOI 10.1016/j.isci.2025.113814 (bioRxiv 10.1101/2025.03.30.642841). Figure-ground modulation tracks visibility; classifier analysis. — PubMed 41280689; [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.03.30.642841v1.full)
- Adjacent modeling: **Cohen-Duwek H, Slovin H, Ezra Tsur E (2022).** "Computational modeling of color perception with biologically plausible spiking neural networks." PLoS Comput Biol 18:e1010648. DOI 10.1371/journal.pcbi.1010648. A model of color filling-in, not fit to VSD maps per the title. — PubMed 36301992
- **Letter stimuli:** no Slovin-lab paper with "letter" stimuli was found in PubMed titles or abstracts.

### Inferences
- The lab's recurring modeling vocabulary is: (i) a retinotopic transform (visual field → cortex) with a cortical spread / point-spread envelope; (ii) local luminance and edge-contrast channels; (iii) center-surround or surround suppression; (iv) a distinction between early (bottom-up) and late (perceptual, figure-ground) phases.
- Our "evoked time window" should be chosen with the late figure-ground and filling-in phase in mind (~200 ms and later; Gilad & Slovin 2015; Zweig et al. 2015). A purely feedforward feature model should fit the early window best (Ayzenshtat et al. 2012).
- The edge-enhanced square response with a "hole" in the center (Zurawel 2014; Zweig 2015; Nivinsky Margalit 2024) is a direct qualitative test our Gabor/CNN model should reproduce for filled shapes.

### Gaps
- Retinotopic-transform and PSF parameters used in Ayzenshtat 2012, Zurawel 2014 and Zurawel 2016 were not extracted (full text not read).
- "Ayelet …" and "Lilach Gonen" were not verified as Slovin co-authors.

---

## Q3. Grinvald/Arieli/Sharon/Shoham, Seidemann/Geisler, Sit et al., and Chavane: forward models of the VSD map

### Takeaway
The established forward model for primate V1 VSD maps is: **stimulus → (RF / spatial filtering) → retinotopic projection with cortical magnification → cortical point-spread / spatial-integration envelope (~mm scale) → contrast gain control or divisive normalization (often delayed or recurrent) → VSD (subthreshold) signal**, plus a membrane-potential-to-spike nonlinearity when relating to spiking.

The Seidemann/Geisler group has the most quantitative versions:
- the gain-control model of Sit et al. 2009;
- lateral interactions (Michel et al. 2018);
- topographic luminance/texture signals (Benvenuti et al. 2018);
- delayed normalization (Chen et al. 2024; Zhou et al. 2024).

The Chavane group fits normalization and traveling-wave models (Reynaud 2012; Chemla 2019; Muller 2014). All are low-parameter mechanistic models of simple stimuli (Gaussians, Gabors, small squares, dots, bars), not learned image-computable models.

### Cited Findings
**Grinvald / Arieli / Sharon / Shoham / Jancke**
- **Grinvald A, Lieke EE, Frostig RD, Hildesheim R (1994).** "Cortical point-spread function and long-range lateral interactions revealed by real-time optical imaging of macaque monkey primary visual cortex." J Neurosci 14:2545–68. DOI 10.1523/JNEUROSCI.14-05-02545.1994.
  - Small sharp-edged stimuli. Activity spreads at least 10× beyond the retinotopic site of initiation, at 100–250 µm/ms.
  - Anisotropic space constant near the V1/V2 border: ~2.7 mm parallel and ~1.5 mm perpendicular. Surrounds suppress.
  - **Origin of the cortical PSF concept for VSD.** — [PubMed](https://pubmed.ncbi.nlm.nih.gov/8182427/)
- **Shoham D, Glaser DE, Arieli A, Kenet T, Wijnbergen C, Toledo Y, Hildesheim R, Grinvald A (1999).** Neuron 24:791–802. DOI 10.1016/s0896-6273(00)81027-2. Blue VSDs enabling high-resolution primate VSD. — PubMed 10624943
- **Sharon D, Grinvald A (2002).** "Dynamics and Constancy in Cortical Spatiotemporal Patterns of Orientation Processing." Science. DOI 10.1126/science.1065916 (Crossref-verified; cat V1, not primate). — [Crossref](https://doi.org/10.1126/science.1065916)
- **Jancke D, Chavane F, Naaman S, Grinvald A (2004).** "Imaging cortical correlates of illusion in early visual cortex." Nature. DOI 10.1038/nature02396 (Crossref-verified; cat area 18, line-motion illusion). — [Crossref](https://doi.org/10.1038/nature02396)
- **Ts'o DY, Frostig RD, Lieke EE, Grinvald A (1990).** Science 249:417–20. DOI 10.1126/science.2165630. ISOI functional architecture of primate V1/V2. — PubMed 2165630
- **Omer DB, Fekete T, Ulchin Y, Hildesheim R, Grinvald A (2019).** Cereb Cortex 29:1291–1304. DOI 10.1093/cercor/bhy099 (spontaneous VSD patterns, awake vs. anesthetized monkeys). — PubMed 29718200
- **Shtoyerman E, Arieli A, Slovin H, Vanzetta I, Grinvald A (2000).** J Neurosci 20:8111–21. DOI 10.1523/JNEUROSCI.20-21-08111.2000. Intrinsic-signal mechanisms and map stability in behaving-monkey V1. — PubMed 11050133

**Seidemann / Geisler (UT Austin)**
- **Yang Z, Heeger DJ, Seidemann E (2007).** "Rapid and precise retinotopic mapping of the visual cortex obtained by VSDI in the behaving monkey." J Neurophysiol 98:1002–14. DOI 10.1152/jn.00417.2007.
  - Swept thin bars produce cortical traveling waves; peak timing gives a retinotopic map with 0.11–0.19 mm precision over ~1 cm² of V1/V2.
  - The map "reliably predicted the locations of the response to small localized stimuli". This is a retinotopy forward model of the kind we need for registering features to cortex. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/17522170/)
- **Chen Y, Geisler WS, Seidemann E (2006).** "Optimal decoding of correlated neural population responses in the primate visual cortex." Nat Neurosci 9:1412–20. DOI 10.1038/nn1792. Gabor detection; decoding, not encoding. — PubMed 17057706
- **Chen Y, Geisler WS, Seidemann E (2008).** J Neurophysiol 99:1366–79. DOI 10.1152/jn.00698.2007 (optimal temporal decoding). — PubMed 18199810
- **Sit YF, Chen Y, Geisler WS, Miikkulainen R, Seidemann E (2009).** "Complex dynamics of V1 population responses explained by a simple gain-control model." Neuron 64:943–56. DOI 10.1016/j.neuron.2009.08.041.
  - Small, brief stimuli (Gabors/Gaussians).
  - Responses rise simultaneously everywhere but peak sooner at the center; offset is uniform. The peak spatial profile and offset are contrast-independent.
  - Explained by a "simple population gain-control model that generalizes earlier single-neuron contrast gain-control models". — [PubMed](https://pubmed.ncbi.nlm.nih.gov/20064399/)
- **Palmer CR, Chen Y, Seidemann E (2012).** "Uniform spatial spread of population activity in primate parafoveal V1." J Neurophysiol 107:1857–67. DOI 10.1152/jn.00117.2011. The subthreshold cortical point image is approximately constant, ~6 × 8 mm², across parafoveal eccentricities, with anisotropies. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/22170967/)
- **Chen Y, Palmer CR, Seidemann E (2012).** "The relationship between VSDI signals and spiking activity of neural populations in primate V1." J Neurophysiol 107:3281–95. DOI 10.1152/jn.00977.2011.
  - A computational model explains VSDI vs. single-unit tuning differences.
  - The VSDI integration area is a Gaussian with space constant ~230 µm. The model can "predict the pattern of population responses". — [PubMed](https://pubmed.ncbi.nlm.nih.gov/22422999/)
- **Chen Y, Seidemann E (2012).** Neuron 74:557–66. DOI 10.1016/j.neuron.2012.03.033 (attention, VSD). — PubMed 22578506
- **Michel et al. (2013)**, Nat Neurosci (see Q1). A model-designed shape stimulus with VSD confirmation. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/24036915/)
- **Yang Z, Heeger DJ, Blake R, Seidemann E (2015).** J Neurophysiol 113:277–94. DOI 10.1152/jn.00610.2013 (long-range traveling waves, dichoptic stimulation). — PubMed 25343785
- **Seidemann E, Chen Y, Bai Y, Chen SC, Mehta P, Kajs BL, Geisler WS, Zemelman BV (2016).** "Calcium imaging with genetically encoded indicators in behaving primates." eLife 5:e16178. DOI 10.7554/eLife.16178. Widefield GCaMP in macaque V1. — PubMed 27441501
- **Benvenuti G, Chen Y, Ramakrishnan C, Deisseroth K, Geisler WS, Seidemann E (2018).** "Scale-Invariant Visual Capabilities Explained by Topographic Representations of Luminance and Texture in Primate V1." Neuron 100:1504–12. DOI 10.1016/j.neuron.2018.10.020 (erratum DOI 10.1016/j.neuron.2018.12.011).
  - Optical imaging (VSD/GCaMP) shows a coarse-scale signal equal to the "projection of the luminance layout of low-SF stimuli to V1's retinotopic map". **The stimulus image itself, retinotopically projected, is a component of the map.** — [PubMed](https://pubmed.ncbi.nlm.nih.gov/30392796/)
- **Michel MM, Chen Y, Seidemann E, Geisler WS (2018).** "Nonlinear Lateral Interactions in V1 Population Responses Explained by a Contrast Gain Control Model." J Neurosci 38:10069–79. DOI 10.1523/JNEUROSCI.0246-18.2018.
  - Two small oriented elements: interactions are strongly **subadditive** at 2–4 mm inter-element cortical distance and become **linear** beyond ~6 mm.
  - Mostly orientation-independent, and captured by a population gain-control model. **The key primate VSD paper on superposition of compound stimuli.** — [PubMed](https://pubmed.ncbi.nlm.nih.gov/30282725/)
- **Chen Y, Ko H, Zemelman BV, Seidemann E, Nauhaus I (2020).** Nat Commun 11:6390. DOI 10.1038/s41467-020-19954-9 (two-photon; uniform spatial pooling model of RF/SF maps). — PubMed 33319775
- **Bai Y, Chen S, Chen Y, Geisler WS, Seidemann E (2021).** "Similar masking effects of natural backgrounds on detection performances in humans, macaques, and macaque-V1 population responses." J Neurophysiol 125:2125–34. DOI 10.1152/jn.00275.2020. VSD with natural-image backgrounds and near-optimal decoding "at the retinotopic scale". — [PubMed](https://pubmed.ncbi.nlm.nih.gov/33909494/)
- **Chen SC, Benvenuti G, Chen Y, Kumar S, Ramakrishnan C, Deisseroth K, Geisler WS, Seidemann E (2022).** eLife 11:e68393. DOI 10.7554/eLife.68393 (optogenetic masking). — PubMed 34982033
- **Chen SC, Chen Y, Geisler WS, Seidemann E (2024).** "Neural correlates of perceptual similarity masking in primate V1." eLife 12:RP89570. DOI 10.7554/eLife.89570. VSD; "a simple model with delayed divisive normalization can qualitatively account for our findings". — [PubMed](https://pubmed.ncbi.nlm.nih.gov/38592269/)
- **Zhou J, Whitmire M, Chen Y, Seidemann E (2024).** "Disparate nonlinear neural dynamics measured with different techniques in macaque and human V1." Sci Rep 14:13193. DOI 10.1038/s41598-024-63685-6.
  - Widefield VSD and GCaMP6f responses are **near-additive in time**, unlike human fMRI/ECoG.
  - Fit by a delayed normalization model. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/38851784/)
- **Wu J, Chen Y, Veeraraghavan A, Seidemann E, Robinson JT (2024).** Nat Commun 15:1271. DOI 10.1038/s41467-024-45417-6 (lensless mesoscopic calcium imaging, head-unrestrained macaque). — PubMed 38341403
- **Zhou J, Chen Y, Whitmire M, … Geisler W (2025).** "Fast neural population dynamics in primate V1 captured by a genetically-encoded voltage indicator." Research Square preprint. DOI 10.21203/rs.3.rs-5851261/v1. GEVI widefield in macaque; peer-reviewed version not verified. — PubMed 39975906
- **Yoshida H, Chen Y, Geisler WS, Seidemann E (2026).** "Wide Dynamic Range of Contrast-Encoding in Neural Responses in Macaque V1." J Neurosci 46. DOI 10.1523/JNEUROSCI.0659-26.2026. Widefield calcium plus electrophysiology; Gaussians up to 900% Weber contrast; no saturation at 100%. — PubMed 42896897
- **Seidemann E, Geisler WS (2018).** "Linking V1 Activity to Behavior." Annu Rev Vis Sci 4:287–310. DOI 10.1146/annurev-vision-102016-061324. Review of the topographic-code framework. — PubMed 29975592

**Chavane (INT Marseille) and collaborators**
- **Chemla S, Chavane F (2010).** "Voltage-sensitive dye imaging: Technique review and models." J Physiol Paris 104:40–50. DOI 10.1016/j.jphysparis.2009.11.009. Also "A biophysical cortical column model to study the multi-component origin of the VSDI signal." NeuroImage 53:420–38. DOI 10.1016/j.neuroimage.2010.06.026. Forward models from neurons to the VSD signal. — [PDF](https://www-sop.inria.fr/members/Sandrine.Chemla/docs/Chemla_JPHYSIOL_PARIS2009.pdf)
- **Reynaud A, Takerkart S, Masson GS, Chavane F (2011).** "Linear model decomposition for VSDI signals: application in awake behaving monkey." NeuroImage 54:1196–210. DOI 10.1016/j.neuroimage.2010.08.041. A GLM-style denoising of single trials, with a 4× SNR gain. Relevant to our noise ceilings. — PubMed 20800686
- **Reynaud A, Masson GS, Chavane F (2012).** "Dynamics of local input normalization result from balanced short- and long-range intracortical interactions in area V1." J Neurosci 32:12558–69. DOI 10.1523/JNEUROSCI.1618-12.2012.
  - VSD in behaving monkey: contrast gain rises with τ ≈ 30 ms and spreads laterally.
  - Fit by divisive normalization with a growing recurrent pool; surround suppression propagates centripetally at 0.1–0.3 m/s.
  - **A normalization model explicitly fitted to primate VSD.** — [PubMed](https://pubmed.ncbi.nlm.nih.gov/22956845/)
- **Muller L, Reynaud A, Chavane F, Destexhe A (2014).** "The stimulus-evoked population response in visual cortex of awake monkey is a propagating wave." Nat Commun 5:3675. DOI 10.1038/ncomms4675. Single-trial wave detection plus a network model. — PubMed 24770473
- **Rankin J, Chavane F (2017).** "Neural field model to reconcile structure with function in primary visual cortex." PLoS Comput Biol 13:e1005821. DOI 10.1371/journal.pcbi.1005821. — PubMed 29065120
- **Chemla S, Muller L, Reynaud A, Takerkart S, Destexhe A, Chavane F (2017).** "Improving voltage-sensitive dye imaging: with a little help from computational approaches." Neurophotonics 4:031215. DOI 10.1117/1.NPh.4.3.031215. — PubMed 28573154
- **Zerlaut Y, Chemla S, Chavane F, Destexhe A (2018).** "Modeling mesoscopic cortical dynamics using a mean-field model of conductance-based networks of AdEx neurons." J Comput Neurosci 44:45–61. DOI 10.1007/s10827-017-0668-2. Mean-field model fitted to monkey VSD. — PubMed 29139050
- **Chemla S, Reynaud A, di Volo M, Zerlaut Y, Perrinet L, Destexhe A, Chavane F (2019).** "Suppressive Traveling Waves Shape Representations of Illusory Motion in Primary Visual Cortex of Awake Primate." J Neurosci 39:4282–98. DOI 10.1523/JNEUROSCI.2792-18.2019. Two-dot apparent motion; a suppressive wave from recurrent gain control in a computational model. — PubMed 30886010
- **Benvenuti G, Chemla S, Boonman A, Perrinet L, Masson GS, Chavane F (2020).** "Anticipatory responses along motion trajectories in awake monkey area V1." bioRxiv. DOI 10.1101/2020.03.26.010017 (Crossref-verified; journal version not verified). — [Crossref](https://doi.org/10.1101/2020.03.26.010017)
- **Racicot I, Muslimov E, Chemla S, Blaize K, Ferrari M, Chavane F (2022).** J Neural Eng 19. DOI 10.1088/1741-2552/aca123 (wide-field optical imaging of macaque visual cortex with a curved detector). — PubMed 36347038
- **Chavane F, Perrinet LU, Rankin J (2022).** Brain Struct Funct 227:1279–95. DOI 10.1007/s00429-022-02455-4 (horizontal connectivity review). — PubMed 35122520
- **Giancani S, Chemla S, Chavane F, Vidal M (2026).** "Cortical Origins of the Flash-Lag Effect Distortions: The Influence of Retinotopic Map Architecture." J Neurosci 46. DOI 10.1523/JNEUROSCI.1953-25.2026. — PubMed 42749492
- **Dugué L, Chavane F (2025).** eLife 14. DOI 10.7554/eLife.106753 (traveling waves across scales, review). — PubMed 41258882

### Inferences
- A **mechanistic baseline** for our project could chain retinotopic warp (Yang 2007-style map), cortical PSF/integration (Gaussian σ ≈ 0.23 mm for local integration per Chen et al. 2012; the larger ~mm spread from Grinvald 1994 and Palmer 2012) and contrast gain control (Sit 2009; Michel 2018). Our Gabor-pyramid ridge model is essentially a learned, linear version of the first stages, without the normalization nonlinearity.
- Michel et al. 2018 predicts our linear model will **overpredict responses to compact compound shapes** (subadditivity at 2–4 mm cortical separation). Adding divisive normalization could be a principled improvement.

### Gaps
- Model equations and parameter values were not extracted from the full texts (Sit 2009, Michel 2013 and 2018, Benvenuti 2018).

---

## Q4. Linear summation / superposition and normalization fitted to VSD for compound stimuli

### Takeaway
- **Spatial superposition** in primate V1 VSD is **subadditive for nearby elements and linear at large cortical separations** (Michel et al. 2018). It is explained by contrast gain control or normalization (Sit 2009; Reynaud 2012; Chen 2024).
- **Temporal superposition** is near-additive for both VSD and widefield GCaMP (Zhou et al. 2024).
- Surround interactions are suppressive (Grinvald 1994; Zurawel 2014).

### Cited Findings
- Spatial superposition and lateral interactions: Michel et al. 2018, DOI 10.1523/JNEUROSCI.0246-18.2018. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/30282725/)
- Temporal additivity in VSD and GCaMP, with a delayed normalization fit: Zhou et al. 2024, DOI 10.1038/s41598-024-63685-6. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/38851784/)
- Normalization dynamics fitted to VSD: Reynaud et al. 2012, DOI 10.1523/JNEUROSCI.1618-12.2012. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/22956845/)
- Delayed divisive normalization for target-on-background stimuli: Chen et al. 2024, DOI 10.7554/eLife.89570. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/38592269/)
- Center-surround and surface/edge model for squares: Zurawel et al. 2014, DOI 10.1523/JNEUROSCI.0848-14.2014. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/25339751/)
- Contextual flanker effects in V1 VSD: Meirovithz et al. 2010, DOI 10.1093/cercor/bhp191. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/19759123/)

### Inferences
- Leave-one-stimulus-out generalization from simple shapes to compound shapes (for example letters built from bars) is likely limited by this subadditivity. A testable prediction is that residuals will be largest where stimulus parts lie within ~2–4 mm of cortex of each other.

### Gaps
- No primate VSD study was found that explicitly tests linear superposition of **whole shapes or letters** from their parts.

---

## Q5. Widefield/mesoscale imaging in marmoset or macaque with deep-net or RF-based predictions, digital twins, and foundation models

### Takeaway
- **Macaque:** the only deep-net "digital twin" of mesoscale optical maps is the Tang/Lee widefield-GCaMP V4 work (2024–2026). Seidemann-lab widefield GCaMP, GEVI and VSD uses RF / gain-control models.
- **Marmoset:** no visual-cortex widefield encoding model was found. Marmoset widefield work found was auditory (tonotopy) or motor, plus a 2026 chamber methods paper.
- **Foundation models:** 2026 foundation-model work on widefield imaging is **mouse, behavior-decoding oriented** (WiCAT, ICML 2026). **No foundation model or deep encoder trained on VSD movies** was found.

### Cited Findings
- Tang/Lee V4 widefield digital twin: Wang et al. 2024 (DOI 10.1038/s41467-024-50821-z); Bian et al. 2025 (arXiv:2511.22050); Jiang et al. 2026 (DOI 10.1093/cercor/bhaf345). — [PubMed](https://pubmed.ncbi.nlm.nih.gov/39080309/); [arXiv](https://arxiv.org/abs/2511.22050); [PubMed](https://pubmed.ncbi.nlm.nih.gov/41701643/)
- Macaque widefield GCaMP / GEVI methods: Seidemann et al. 2016 (eLife); Wu et al. 2024 (Nat Commun); Zhou et al. 2025 (preprint); Yoshida et al. 2026 (J Neurosci). — PubMed IDs 27441501, 38341403, 39975906, 42896897
- Marmoset:
  - Song X, Guo Y, Chen C, Lee JH, Wang X (2024). Curr Res Neurobiol 6:100132. DOI 10.1016/j.crneur.2024.100132 (auditory, multimodal widefield optical imaging).
  - Marguin J et al. (2026). J Neurosci Methods 425:110619. DOI 10.1016/j.jneumeth.2025.110619 (chamber implant for chronic optical recordings in marmosets, Chavane co-author).
  - Neither includes a visual encoding model. — PubMed 38799765, 41205655
- Foundation and deep sequence models of widefield imaging (mouse; context only):
  - Hosseini, Erturk, Hashemi, Shanechi (2026). "Cross-Subject Modeling for Widefield Calcium Imaging via Atlas-Aligned Spatiotemporal Tokenization" (WiCAT), PMLR 306 / arXiv 2607.09754. Pretrained, cross-subject, behavior decoding.
  - A NeurIPS 2025 workshop benchmark for forecasting widefield activity (arXiv 2510.18037).
  - CalM (arXiv 2604.04958), trained on single-neuron traces rather than widefield movies. — [PMLR](https://proceedings.mlr.press/v306/hosseini26a.html); [arXiv 2510.18037](https://arxiv.org/pdf/2510.18037.pdf); [arXiv 2604.04958](https://arxiv.org/pdf/2604.04958)
- Mouse widefield + CNN (decoding direction): De Luca D, Moccia S, Lupori L, Mazziotti R, Pizzorusso T, Micera S (2023). "Convolutional neural network classifies visual stimuli from cortical response recorded with wide-field imaging in mice." J Neural Eng 20. DOI 10.1088/1741-2552/acc2e7. — PubMed 36893458
- Rodent in-silico VSD forward model (biophysical, not image-computable): "In silico voltage-sensitive dye imaging reveals the emergent dynamics of cortical populations" (Nat Commun 2021). — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8206372/)
- Related: Ben Yehoshua & Slovin (2022) and Nivinsky Margalit & Slovin (2024) compare mouse and monkey V1 VSD responses to shapes and surfaces (see Q2).

### Inferences
- Our project sits between two literatures:
  - the Tang/Lee widefield digital twin, which has the same input→output form but a different modality, area and data scale;
  - the Seidemann/Slovin/Chavane mechanistic VSD models, which have the same modality and area but are hand-built.
- Citing both, and benchmarking against a mechanistic retinotopy + PSF + gain-control baseline, would position the work clearly.

### Gaps
- Not verified: whether Wang et al. 2024 reported noise-ceiling-normalized per-pixel accuracy, and how many images were used for training vs. test.
- Marmoset visual widefield encoding: none found, but Google Scholar was not searched directly.
- The WiCAT metadata comes from search snippets of the PMLR/ICML pages; author first names and details were not opened.
