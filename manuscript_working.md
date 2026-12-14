# Adaptive Reliability-Gated Fusion of Heterogeneous Biological Evidence for RNA Modification-Type Classification

## Abstract

Not every source of evidence carries the same weight, and the weight changes with the modality, the class and even the individual sample. A fixed fusion weight cannot withdraw a modality at the sites where it has nothing useful to say, while a learned gate that is left unconstrained can saturate into a near-constant and stop responding to missing inputs. ARGF (Adaptive Reliability-Gated Fusion) is built around this problem. It keeps a strong anchor modality as the base prediction and adds each auxiliary modality through a gate that depends on the current sample and class. Instead of treating reliability as a hidden quantity to estimate, we read it as evidence availability: the learned gate is multiplied by a deterministic anchor with no learned parameters, which scales a channel down with its usable evidence and closes it exactly when that evidence is absent. We instantiate the framework for RNA modification-type classification using multi-length sequence windows, predicted RNA secondary structure and positional RNA-binding protein (RBP) evidence from 30 proteins on 1,082,044 RMBase-derived sites. On the internal test set ARGF attains a Macro AUPR of 0.924 (0.929 ± 0.002 over three seeds), a significant gain over the sequence-only anchor at 0.884 (paired cluster-bootstrap q = 0.010), but it stays statistically tied with the strongest learned fusion baselines. On a frozen external benchmark it reaches 0.815, level with the best static-residual fusion and ahead of highway under distribution shift. The anchor closes the RBP gate exactly when the sensors are removed, and shuffled-input experiments confirm the model still uses the real evidence when it is present. The takeaway is practical: availability-gated residual fusion offers a transferable way to combine evidence whose reliability is conditional rather than fixed.

*Keywords*: information fusion; multimodal learning; reliability gating; residual networks; RNA modification; RNA-binding proteins.

## 1. Introduction

Fusion is worth doing only when the sources actually complement each other. In a lot of applied work one modality is strong and always available — here it is the nucleotide sequence, which already gives a competent predictor on its own — and the extra modalities help for some classes and some samples but not others. Give every modality a fixed weight and this conditional value is lost: the same contribution stays in place at a site where the auxiliary evidence is missing, noisy, or just beside the point. So the real question is not whether to fuse at all. It is how to set each auxiliary source's contribution locally, and how to hold it back when its evidence is not there.

RNA modification typing is a clear case in point. RNA carries dozens of chemically distinct modifications, and quite a few share the same central base or much the same local sequence pattern, so sequence alone does not always separate them. The experimental side has scaled up fast — MeRIP-seq, miCLIP, chemical-detection methods and nanopore sequencing now produce large modification maps — but these assays differ in coverage, bias and resolution, and each needs the right samples. A computational predictor can still rank candidates first. The catch is that most classical tools handle one modification at a time, in a binary setting, which does not tell you which modification sits at a site already known to be modified. The multi-modification methods widen the scope, but they run on different tasks, label sets and input data, so their published numbers cannot be compared directly.

Two contextual modalities sit alongside the sequence here. The predicted RNA secondary structure gives local pairing information, but it is computed from the sequence and so cannot count as an independent source. The positionally matched RBP binding evidence, drawn from eCLIP experiments [1], is a different kind of context and is not a deterministic function of the local sequence. The important part is that neither modality is on tap everywhere. RBP coverage is sparse across the genome, and how much usable evidence you get changes sharply between coding and non-coding regions. That makes the task a realistic place to study availability-aware fusion, rather than a tidy example where every modality is complete at every sample.

The obvious move is to let a network learn the weights. In practice it does not quite work: with a zero-initialised output layer, a purely learned gate is dominated by the class prior and can saturate. In our own pilot runs an unconstrained gate settled near a constant and would not budge when the sensors were removed or the inputs shuffled. Whatever the overall accuracy, a gate that never reacts to the input is not a reliability weight. So we split two things that are usually run together. A *learned* component decides how hard to lean on a modality once evidence is present, and a deterministic *availability anchor*, computed straight from the input with no learned parameters, closes the gate when evidence is absent. The learned part carries the content response; the anchor carries the one behaviour it cannot pick up on its own.

On that basis, the work contributes the following.

1. ARGF itself, a generic residual fusion framework. A strong anchor modality forms the base, and each auxiliary modality enters through its own residual channel with a sample- and class-specific gate. We describe the framework on its own, without the RNA application, before plugging in concrete encoders.

2. A deterministic evidence-availability anchor, multiplied with the learned gate. It has no parameters, is built from the input's presence channel, and shuts the auxiliary gate exactly when the relevant sensors are absent.

3. A way to validate fusion gates in practice — how they respond to real versus removed evidence, how gate values track actual gain, how well they calibrate, and how sensitive they are to priors and scales. The early, late, static-residual, cross-attention and highway baselines all run under the same training budget.

4. A broad transferability check. The core framework stays fixed while we vary sensor subsets, remove modalities, corrupt inputs, move across label spaces, test on an external benchmark and a second species (mouse), and hold out genomic regions.

5. A one-vs-rest conversion on the same sites, which lets us place the unified model next to task-specific single-modification predictors.

The rest of the paper moves through the fusion literature and reliability-aware work (Section 2), the ARGF formulation and its RNA instantiation (Section 3), the controlled experiments (Section 4), the scope and limitations (Section 5), and the conclusions (Section 6).

## 2. Related Work

### 2.1 Fusion paradigms

Fusion methods are usually grouped by the stage where the sources meet. *Early* (feature-level) fusion projects each modality into a shared representation and concatenates them before one classifier, so it can capture cross-modal interactions. The downside is that a weak or missing modality can corrupt the shared representation, and the contribution of each source gets tangled together. *Late* (decision-level) fusion keeps separate classifiers and combines their outputs, usually by averaging or a learned static weight. It survives a single faulty encoder and is easy to extend, but the combination rule is fixed, so it cannot weight differently from sample to sample. *Hybrid* methods borrow from both.

Gated and attention-based fusion sit somewhere between the two. A gate is a learned scalar, or a vector of per-class scalars, that tunes a modality's contribution for the current input. Highway networks [3] and gated multimodal units [4] use input-dependent gates to blend a candidate transform with a skip path. Cross-attention [5] lets one modality query tokens from another and gives a content-weighted mix without an explicit anchor, and residual learning [6] similarly adds a learned correction to a fixed base. These are expressive mechanisms, but nothing forces an unconstrained gate to react when a modality drops out. With the wrong initialisation, or under class imbalance, it can settle near a constant — exactly what we see in the pilot runs. ARGF keeps an explicit anchor logit and a residual path, and then multiplies the learned gate by a deterministic availability anchor that provides the guarantee the learned part cannot.

### 2.2 Reliability- and uncertainty-aware fusion

Another line of work makes fusion conditional on estimated reliability or uncertainty. Sources get weighted by predictive variance, learned confidence, or disagreement across models, and the uncertainty estimates can push out-of-distribution modalities down. Gated mixture-of-experts and confidence-weighted ensembles apply the same idea at the level of whole sub-networks. What these methods share is a need for calibrated uncertainty estimates [7], which rest on their own model assumptions and are hard to validate on a single dataset.

We take a different line. Instead of estimating a modality's latent reliability, we lean on the directly observable *availability* of evidence — whether a sensor contributes a presence signal at all — and treat that as a working, testable reliability signal. The learned component still adapts to content once evidence is present, while the availability case gives a behaviour we can check directly rather than assume.

### 2.3 Multimodal learning in biology

Biological data is multimodal by nature, and fusion has been used across sequences, structures, interaction networks and functional assays. In genomics, sequence models are joined with chromatin signals, conservation and expression; in protein work, sequence, structure and functional annotations are fused to predict properties. Within information fusion venues, multimodal omics integration — including methods that gate or weight sources by how informative they are — sets a precedent for treating the fusion rule, not the biological endpoint, as the main contribution. That is the positioning we follow. The RNA task is the application where a general gated residual mechanism gets evaluated.

### 2.4 Computational prediction of RNA modifications

Single-modification predictors range from classical sequence-feature models, including random-forest and kernel methods for m6A and pseudouridine, to deep models for individual tasks: SRAMP [14] and WHISTLE [15] for m6A, DeepPromise [16] across several tasks, and iRNA-PseU [17] and iRNA-m7G [18] for pseudouridine and m7G. Multi-modification predictors instead keep several labels in one model — attention- and Transformer-based multi-label systems, models built on pretrained sequence representations, and approaches that add biological context to a frozen language model. This last group is the closest competitor in scope and shares much of the data pipeline, though its architecture and the way context is integrated differ. Two things drove our design. Multi-modification benchmarks rarely compare fusion rules with the same encoders and budgets, so any gain is hard to attribute; and scores from different tasks and label sets are not directly comparable. These are the reasons behind the controlled E1 comparison and the explicit reference framing we give the single-task tools in E6.

## 3. Method

We describe ARGF first without tying it to any task, then show how it is instantiated for RNA modification classification with three concrete encoders. The symbols in Section 3.1 stay generic, and Section 3.3 maps them onto the sequence, structure and RBP branches used in the experiments.

### 3.1 General formulation

Call the anchor modality modality 0, with representation h0, and index the auxiliary modalities by m = 1,...,M with representations hm. The anchor is the modality that is always available and predictive on its own — in our application, the sequence. Its head produces a base logit for each class c:

z0(c) = f0(h0).

For each auxiliary modality, a learned gate works out a sample- and class-specific weight from how the anchor and the modality interact. Writing that interaction as I(h0, hm) = [h0, hm, h0 ⊙ hm, |h0 − hm|], the gate is

g_m(c) = sigmoid( q_m( I(h0, hm) ) + b_m(c) ),

where q_m is a learned network and b_m(c) a learnable class prior. This gate responds to content, but nothing makes it close when evidence is missing.

So we define a deterministic availability anchor a_m ∈ [0,1] straight from the raw input x_m, with no learned parameters:

a_m = A(x_m),

and multiply it by the learned gate to get the effective gate

g̃_m(c) = g_m(c) · a_m.

The anchor is built so that a_m = 0 whenever the modality has no usable evidence, which forces g̃_m(c) = 0 for every class no matter what the learned component does. With evidence present, a_m > 0 and the learned gate is back in charge of the magnitude. For a modality that is always available, A(x_m) is simply one at every sample, the anchor drops out and the learned gate stands alone; the anchor only does real work where a modality can go missing.

An auxiliary head produces a residual r_m(c), and the fused logit adds the scaled, gated residual on top of the anchor logit:

z(c) = z0(c) + Σ_m s_m · g̃_m(c) · r_m(c),

where s_m is a fixed or learnable residual scale. Keeping the residual form means the anchor prediction stays the common reference, and each modality's contribution is additive and can be measured on its own. The model is trained end to end with a class-weighted loss on the main and auxiliary heads, plus optional gate regularisers:

L = L_main + Σ_k λ_k L_aux,k + λ_g L_gate.

### 3.2 What the availability anchor guarantees

The anchor gives one exact, testable property:

*If an auxiliary modality has no usable evidence at a sample, its effective gate is zero there, whatever the learned gate says.*

That is the only claim placed on the anchor, and it is a statement about evidence availability. The experiments below test it directly by removing sensors, modalities and inputs.

### 3.3 RNA instantiation: problem setup

The task is to classify the modification type at a site already annotated as modified. Each site carries one of twelve labels (Am, Cm, Gm, Um, m1A, m5C, m5U, m6A, m6Am, m7G, pseudouridine Ψ, and inosine I), and the model has twelve outputs. For any one class, all the other classes make up the one-versus-rest comparison group. The anchor is the sequence, and the two auxiliary modalities are predicted structure (m = 1) and positional RBP evidence (m = 2). All three branches use 128-dimensional representations, and the encoders are reused unchanged across every fusion strategy, so the only thing that differs between comparisons is the fusion rule.

### 3.4 Modality encoders

*Multi-length sequence branch.* We encode centered windows of 41, 101 and 201 nt. Each nucleotide gets an integer code, backed up by overlapping 2-mer and 3-mer tokens; separate trainable tables embed these into 128 dimensions and the embeddings are summed at each position. Every window length has its own encoder, built from parallel one-dimensional convolutions with kernel widths 3, 5, 7 and 9 and then a bidirectional GRU. The recurrent outputs are pooled four ways — the central-nucleotide state, a local mean, a center-conditioned attention pool and a global maximum — concatenated and projected to 128 dimensions. A length-gating network then blends the three length-specific logits with softmax weights, giving the anchor logit z0 and the pooled anchor representation h0.

*Structure branch.* The centered 41-nt sequence is folded with RNAfold [2]. Each nucleotide carries a binary pairing flag, and six scalar descriptors are computed: the center pairing status, paired-nucleotide fractions over the central 11 nt, 21 nt and the full window, the minimum free energy per nucleotide, and the span of unpaired nucleotides around the center. These scalars are standardised using training-set statistics. The pairing flags are embedded per nucleotide and pass through two graph-attention layers over the RNA backbone, and the resulting summaries join the scalar descriptors to form the structure representation h1. Since all of this comes from the input sequence, the structure branch is not an independent source.

*RBP positional branch.* For each of 30 RBPs, the ±200 bp region around the site is split into six signed distance bins. Seven features per RBP and bin cover peak presence, peak count, maximum and mean signal, summit closeness, overlap fraction and strand-match fraction, producing a 30 × 6 × 7 tensor. After a shared projection and learned RBP and bin identity embeddings, twelve class-specific queries attend over the 180 tokens to give class-conditioned RBP representations h2. Unlike structure, this evidence is not a deterministic function of the local sequence.

### 3.5 Gated residual fusion in the instantiation

The structure residual comes from the sequence–structure interaction I(h0, h1), with a structure gate supplying the per-class weight. There is no availability anchor on this branch, and that is deliberate. RNAfold produces a structure for every sequence, so the structure modality is present at every sample and its anchor a_1 would be the constant one; multiplying by it changes nothing. The learned gate g_1 is the whole weight here, and what gets added to the anchor logit is

r̃_1(c) = s_1 · g_1(c) · r_1(c), with s_1 = 0.5.

The hard availability guarantee only bites where evidence can actually go missing, which is the RBP channel next.

For the RBP modality, the learned gate is joined to a deterministic availability anchor built from the binary presence channel, the first of the seven RBP features. Let n count the observed RBP × bin evidence units, i.e. the presence indicators summed over the 30 RBPs and six bins,

n = Σ_{j,b} presence(x_2)_{j,b},

and let k = 10 be the anchor temperature. The anchor multiplies a hard availability mask by a saturating soft term,

a_2 = 1{n > 0} · (1 − exp(−n/k)).

The hard mask pulls a_2, and therefore the effective gate, to exactly zero when no RBP contributes a presence signal, without involving any learned parameter. The soft term climbs with the amount of evidence and passes 0.95 once roughly 30 units are observed, which keeps a raw sparse presence mean from over-suppressing the channel. The effective RBP gate is g̃_2(c) = g_2(c) · a_2. Its residual pairs a direct class-specific linear mapping of h2 with an interaction term that conditions h2 on the joint sequence–structure context, giving

r̃_2(c) = s_2 · g̃_2(c) · ( r_2,evidence(c) + r_2,interaction(c) ), with s_2 = 0.1.

The final logit is z(c) = z0(c) + r̃_1(c) + r̃_2(c), normalised by softmax over the twelve classes.

### 3.6 Training strategy

Every strategy is trained on the same frozen partition with the same class-weighted cross-entropy. For class c the weight starts from its count n_c, w_c ∝ (N / n_c)^p with p = 0.5, and the weights are normalised to a mean of one. The main classifier and the active auxiliary heads use the same set. Optimisation runs on AdamW with an initial learning rate of 3 × 10⁻⁴ and weight decay 10⁻⁴, a cosine schedule for up to 50 epochs, dropout 0.4 and gradient clipping at norm 1. The batch size is 256 with four gradient-accumulation steps. If the validation Macro AUPR does not improve by at least 10⁻⁴ for eight epochs, training stops and the validation-selected checkpoint goes to testing. The auxiliary losses and gate regularisers keep the coefficients from the verified configuration, and an inactive branch carries no auxiliary loss. The primary metric is Macro AUPR, the mean one-versus-rest average precision over the classes with test positives; Macro AUC, Macro F1, per-class precision/recall/F1, Matthews correlation coefficient (MCC), balanced accuracy and global MCC are reported as well.

### 3.7 Algorithm

The end-to-end computation, at training and inference time, is laid out below. The anchor is computed from the raw input inside the forward pass, so there is no separate calibration stage.

```
Algorithm 1: ARGF forward pass
Input: anchor x0, auxiliary inputs x1..xM, class set C
1. h0 <- AnchorEncoder(x0);  z0 <- f0(h0)
2. for m in 1..M:
3.     hm <- Encoder_m(xm)
4.     gm <- sigmoid(q_m(I(h0, hm)) + b_m)        # learned gate
5.     am <- AvailabilityAnchor(xm)               # deterministic, no parameters
6.     gtilde_m <- gm * am                         # effective gate
7.     rm <- ResidualHead_m(h0, hm)
8.     z <- z0 + s_m * gtilde_m * rm
9. return softmax_C(z)
```

### 3.8 Statistical protocol

All paired comparisons use cluster bootstrap [12] rather than resampling individual sites. The resampling unit is the CD-HIT [10] 80% sequence cluster, with MMseqs2 [11] as an equivalent scalable alternative, and the unit respects the split so related sequences are never counted as independent observations. We draw 2,000 cluster resamples, report 95% confidence intervals and correct the paired tests across comparisons with the Benjamini–Hochberg false-discovery rate [13]. Where distributions are compared, paired nonparametric tests are used and effect sizes are reported alongside the p-values. The primary seed is 42, while 17 and 73 measure training variability; the E5 analysis varies the class-weighting strength and gate initialisation rather than adding more seeds. Since every strategy shares the same split, encoder family, budget and hyperparameter search effort, any difference comes down to the fusion rule.

## 4. Experiments

### 4.1 Datasets and benchmark setup

*Internal benchmark.* The human sites come from RMBase v3.0 [8]. Distinct 41-nt sequences are clustered with CD-HIT-est [10] at 80% identity and 80% coverage, and whole clusters are assigned to training, validation and test, so no related sequence crosses a partition. The final set holds 1,082,044 sites — 865,582 training, 108,251 validation and 108,211 test — across twelve labels. The imbalance is severe: m6A dominates and several classes are rare. All 48 m6Am sites land in training or validation with none in test, so the test set can evaluate eleven classes, and m5U has only six test sites. The per-class counts sit in the supplementary tables.

*External benchmark.* The external sites come from the independent NaRMBench real-sample benchmark [9]. After clustering the internal and external sequences together at 80%, we filter out any coordinates that overlap the internal set. What remains is 96,352 sites in six classes (m6A, pseudouridine, inosine, m5C, m1A and m7G). This set is used only for evaluation, on frozen models with no external tuning, and its sequence column arrives in the same windowed form as the internal data.

*Cross-species data.* The mouse (mm10) sites for six classes also come from RMBase v3.0 [8], and structures are folded locally with the same protocol used for the human sites. This study has no matched mouse RBP sensors, so the RBP channel is absent, the anchor closes that gate and the model runs on sequence and structure alone. Because the species has no cluster identifiers, the mouse sites use a stratified 80:10:10 random split at the site level rather than a cluster split. That departure from the human protocol is recorded as a limitation.

*Genomic-region data.* The internal sites are also grouped into six annotated regions: CDS, 3′ UTR, intron, exon, 5′ UTR and intergenic. A model is trained on CDS and each other region is held out in turn for testing, which probes transfer across contexts that differ in RBP coverage and class composition.

### 4.2 E1: controlled comparison of fusion rules

E1 isolates the fusion rule by holding the encoders and the budget fixed. Seven configurations go head to head: B0, the sequence-only anchor; B1, early concatenation; B2, late probability averaging; B3, a static residual with fixed validation-set gates; B4, cross-attention; B5, highway/GLU; and B6, the full ARGF. B3 is the control that matters most. It keeps the same residual architecture but swaps the dynamic gate for a constant, so the B3–B6 gap is the clean contribution of adaptive gating.

Table 1. Internal test performance across fusion strategies (Macro AUPR primary). All values are observed on the held-out test split.

| Strategy | Macro AUPR | Macro AUC | Macro F1 | Global MCC | Balanced acc. | Δ vs B0 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 sequence | 0.8840 | 0.9974* | 0.8444 | 0.9627 | 0.8687 | — |
| B1 early | 0.9162 | 0.9990* | 0.8805 | 0.9733 | 0.8852 | +0.0322 |
| B2 late | 0.8597 | 0.9921* | 0.3558 | 0.8283 | 0.3064 | −0.0243 |
| B3 static residual | 0.9109 | 0.9987* | 0.8438 | 0.9668 | 0.8948 | +0.0269 |
| B4 cross-attention | 0.9187 | 0.9983* | 0.8783 | 0.9690 | 0.8991 | +0.0347 |
| B5 highway | 0.9324 | 0.9989* | 0.8652 | 0.9686 | 0.9035 | +0.0484 |
| B6 ARGF | 0.9241 | 0.9989* | 0.8616 | 0.9688 | 0.8944 | +0.0401 |

*Macro AUC averages the 11 evaluable per-class values; m6Am has no test positives and is left out, which is why the evaluator's unguarded macro-AUC field returns NaN.

The paired cluster-bootstrap intervals and BH-FDR q-values for B6 against the other six strategies are in Supplementary Table S1. Read against the pre-specified rule, the picture is mixed. B6 clears the sequence-only anchor B0 (mean Δ = 0.0364, 95% CI [0.008, 0.075], q = 0.0105) and the late average B2 (mean Δ = 0.0671, CI [0.030, 0.113], q = 0.0030). Versus the static residual B3 the gap is small and not significant (mean Δ = 0.0102, CI [−0.004, 0.029], q = 0.268), and B6 is also tied with B1, B4 and the strongest baseline B5 (point estimate −0.0094, CI [−0.028, 0.002]). ARGF matches the strongest rules while trading B3's one constant gate for sample-level reliability weights that can be audited, and the next section looks at how those weights behave. One note on the numbers: the E1 B6 checkpoint here (0.9241) and the independently trained E5 seed-42 checkpoint (0.9300) are separate models from separate processes, and Section 4.7 explains why one nominal seed gives two checkpoints.

### 4.3 E2: operational validation of the gates

E2 checks whether the gate behaves like a real conditional weight, and we answer it on four fronts.

*E2a Authenticity response.* Two questions stay separate. The availability guarantee is exact — once all RBP sensors are gone, the hard mask closes the RBP gate to zero (Table 2). When the evidence is present but shuffled, the gate barely moves: the mean gate is identical to four decimals for both modalities (structure 0.1331 vs 0.1331; RBP 0.1540 vs 0.1540). The paired tests do return tiny p-values at N = 108,211, but the effect size is essentially zero, which is what you would expect. The anchor measures the amount of evidence, and bin-shuffling leaves that amount alone. So the gate certifies availability, not the authenticity of evidence that is present. The shuffled inputs still hurt Macro AUPR (E4d), which shows the model leans on the spatial arrangement even though the gate does not flag the shuffle.

*E2b Gate-to-gain correlation.* Here the gate is compared with the modality's signed contribution to the true-class logit. The gated contribution has the gate built in as a factor, so its high Spearman correlation (0.920 structure, 0.957 RBP) is partly mechanical. The stricter test uses the ungated raw head delta, which does not depend on the gate, and the correlations stay positive: 0.860 for structure and 0.547 for RBP. That backs reading the gate as a weight that grows where the modality is genuinely useful, with the RBP correlation clearly the weaker of the two.

*E2c Prior, scale and temperature sensitivity.* A dedicated run varies the gate prior, the two fixed residual scales and the anchor temperature on the same test split, and we keep full retraining separate from deterministic inference-time scans. Across five gate-init logits from −4 to 0, every fully retrained model stays in the same top tier (Macro AUPR 0.914–0.933). The mean RBP gate barely reacts to its initial value (0.638–0.640), while the purely learned structure gate swings much more (0.884–0.981). We report the magnitudes as they are instead of forcing a pre-set order: the structure gate is numerically larger here, but a gate value is not a contribution on its own, and the structure residual is weak and near-constant while the RBP channel supplies the reliable increment. The two scales behave quite differently. Moving the structure scale over 0.1–1.0 hardly changes the score (0.917–0.924). Push the RBP scale up from its 0.1 default and the score falls hard, down to 0.697 at 1.0, so the small RBP scale is a real constraint, not a harmless number. The anchor temperature k ∈ {5, 10, 20} moves the mean RBP gate (0.710 / 0.640 / 0.528) but leaves Macro AUPR almost flat (0.924 at all three). The head-metric conclusion, in other words, does not depend on one hand-picked setting, and the same run also shows which constants actually matter.

*E2d Calibration.* Reliability diagrams bin the gate against the share of positive modality contributions. The calibration errors are large (ECE 0.849 structure, 0.636 RBP), and the structure gate is so close to constant across samples that almost every site lands in one bin. Improving the calibration is open work.

Table 2. Gate mechanism summary on the internal test set.

| Quantity | Structure | RBP |
| --- | --- | --- |
| Mean gate, real inputs | 0.1331 | 0.1540 |
| Mean gate, shuffled inputs | 0.1331 | 0.1540 |
| Spearman: gate vs gated contribution | 0.9197 | 0.9567 |
| Spearman: gate vs ungated raw delta | 0.8600 | 0.5467 |
| Calibration error (ECE) | 0.8491 | 0.6362 |
| Gate under full sensor removal | n/a | 0 (exact) |

Table 2b. E2c sensitivity on the internal test split. Prior rows are full-scale retrained models; scale and anchor-temperature rows are deterministic inference-time scans of the fixed E1 B6 weights.

| Factor | Value | Macro AUPR | Mean struct gate | Mean RBP gate |
| --- | --- | --- | --- | --- |
| Gate init logit (retrained) | −4 | 0.9252 | 0.884 | 0.640 |
| Gate init logit (retrained) | −3 | 0.9327 | 0.935 | 0.638 |
| Gate init logit (retrained) | −2 | 0.9143 | 0.889 | 0.640 |
| Gate init logit (retrained) | −1 | 0.9268 | 0.918 | 0.640 |
| Gate init logit (retrained) | 0 | 0.9306 | 0.981 | 0.640 |
| Structure scale (inference) | 0.1 | 0.9174 | — | — |
| Structure scale (inference) | 0.25 | 0.9216 | — | — |
| Structure scale (inference) | 0.5 (default) | 0.9241 | — | — |
| Structure scale (inference) | 1.0 | 0.9237 | — | — |
| RBP scale (inference) | 0.1 (default) | 0.9241 | — | — |
| RBP scale (inference) | 0.25 | 0.9076 | — | — |
| RBP scale (inference) | 0.5 | 0.8539 | — | — |
| RBP scale (inference) | 1.0 | 0.6969 | — | — |
| Anchor temp k (inference) | 5 | 0.9238 | — | 0.710 |
| Anchor temp k (inference) | 10 (default) | 0.9241 | — | 0.640 |
| Anchor temp k (inference) | 20 | 0.9236 | — | 0.528 |

### 4.4 E3: external independent validation

The frozen E1 models are scored on the 96,352 external sites with no retuning, and all seven strategies run under the same protocol within the external six-class label space. Every strategy comes out lower than it did internally, which confirms a real distribution shift, but the ordering shifts in a direction that suits adaptive gating. ARGF reaches Macro AUPR 0.8154 and beats sequence-only, early, late, cross-attention and highway (all q = 0.0006). It even moves ahead of highway on the external data, whereas highway was slightly higher internally. Against the static residual B3 it is statistically tied (point difference −0.0005, q = 0.602), so the external evidence again points to robustness and sample-level auditability rather than a head-metric edge over a well-tuned static gate. RBP coverage is a touch higher externally (0.1649 vs 0.1468), so the retained performance cannot be blamed on different sensor availability. The remaining gap to the internal scores reflects the wider feature and cohort shift between the two benchmarks.

Table 3. External performance across strategies on the six NaRMBench classes (frozen models, no retuning).

| Strategy | Macro AUPR | Macro F1 | Global MCC |
| --- | --- | --- | --- |
| B0 sequence | 0.7537 | 0.7510 | 0.7788 |
| B1 early | 0.8013 | 0.7520 | 0.7763 |
| B2 late | 0.7227 | 0.3037 | 0.2907 |
| B3 static residual | 0.8159 | 0.7612 | 0.7837 |
| B4 cross-attention | 0.7765 | 0.7496 | 0.7691 |
| B5 highway | 0.7921 | 0.7534 | 0.7707 |
| B6 ARGF | 0.8154 | 0.7556 | 0.7702 |

Table 4. RBP evidence coverage on internal versus external test sites (fraction of RBP x bin presence units that are non-zero).

| Test set | RBP presence coverage |
| --- | --- |
| Internal (RMBase) | 0.1468 |
| External (NaRMBench) | 0.1649 |

The external coverage sits close to and slightly above the internal value, so a collapse in RBP availability does not explain the external result.

### 4.5 E4: generalisation across a broad condition set

To check whether the framework only works on one complete-data setting, E4 perturbs the input and the task along several axes and keeps the conditions that show how the model responds. The core framework and hyperparameters stay fixed throughout.

*E4a Sensor subsetting.* At test time we cut the available RBP sensors from 30 down to 20, 10, 5 and 0. The mean RBP gate follows the amount of evidence monotonically (0.640, 0.570, 0.426, 0.278, 0) and hits exactly zero with no sensors, while Macro AUPR eases down rather than falling off a cliff (0.924, 0.920, 0.914, 0.909, 0.905). The fixed protocol keeps the first k channels, which makes it a channel-order stress test. Ten random subsets at each k give 0.910 ± 0.003 (k = 5), 0.916 ± 0.003 (k = 10) and 0.921 ± 0.001 (k = 20), and the fixed first-k values fall inside those intervals. The dose–response therefore tracks the amount of evidence, not the particular channel order.

*E4b Modality removal.* The full model is compared with an RBP-removed and a fully structure-removed variant. The structure variant zeroes the pairing flags, the pair graph, the pair weights and all six scalar inputs, after which the branch — which never reads the nucleotide sequence — emits a constant with no sample-specific information. Taking RBP out, which also closes its gate through the hard mask, pulls Macro AUPR down from 0.9241 to 0.9053. Removing the structure branch almost leaves the score alone at 0.9228, a drop of just 0.0012. The two auxiliary channels clearly operate on very different scales, and the near-null structure effect is a negative result for these RNAfold-derived features.

*E4c Label-space transfer.* The twelve-class model is evaluated inside the six-class label space it shares with the external benchmark, which tests a move to a different output structure without touching the encoders.

*E4d Input corruption.* Two controlled corruptions come in. Gaussian noise is added only to the non-presence RBP channels, while the first presence channel and therefore the availability mask are held fixed. The mean gate moves by less than 4 × 10⁻⁷ and Macro AUPR stays put (0.9241 to 0.9241), so with a fixed mask the learned component is robust to this perturbation. The sequence corruption hits all three 41/101/201-nt windows rather than one tensor. Masking the central positions across every window pulls Macro AUPR down hard to 0.2160, which confirms the sequence anchor carries most of the signal. Masking each window on its own gives 0.753 (41), 0.742 (101) and 0.889 (201), a hint that the longer window partly duplicates the shorter ones.

*E4e Cross-species (mouse).* On the six-class mouse data, ARGF and a sequence-only model train under the same protocol, with the RBP channel absent — the anchor and mean RBP gate are exactly zero — and a mean structure gate of 0.791. Both reach Macro AUPR 0.999 and are effectively tied (0.9986 vs 0.9986), so the structure residual adds no measurable head-metric gain here. The near-ceiling score comes from the task rather than the fusion: five of the six classes are almost fixed by the central base (m6A and m1A on A, m5C on C, m7G on G, pseudouridine on U), and the site-level random split does not use the human cluster control. Exact-sequence leakage is low (1.58% of test sequences recur in training), though near-homologues are not isolated. This condition shows the framework is portable and the availability guarantee carries across species.

*E4f Held-out genomic regions.* The CDS-trained model is tested on held-out sites from all six regions. The RBP gate tracks the sharp regional differences in evidence coverage and bottoms out on the sparse intergenic set (0.178 versus 0.50–0.76 elsewhere), while the structure gate stays almost constant (0.60–0.63). Performance stays usable on every region (Macro AUPR 0.60–0.83) rather than collapsing once it leaves the training region, though the lower exon and intron scores reflect a genuine covariate shift. This sub-experiment has no sequence-only counterpart, so it backs cross-region portability and gate responsiveness.

Table 5. E4 generalisation summary (Macro AUPR and gate diagnostics). Human-axis values are observed; mouse and region rows are completed in Sections 4.5.1 and 4.5.2.

| Condition | Macro AUPR (ARGF) | RBP gate / anchor | Structure gate | Reference |
| --- | --- | --- | --- | --- |
| E4a keep 30 / 20 / 10 / 5 / 0 | 0.924 / 0.920 / 0.914 / 0.909 / 0.905 | 0.640 / 0.570 / 0.426 / 0.278 / 0 | ~0.13 | full data |
| E4b full / no RBP / no structure (full) | 0.924 / 0.905 / 0.923 | 0.640 / 0 / 0.640 | ~0.13 | full data |
| E4c 12→6 label space | 0.815 | 0.640 | ~0.13 | external |
| E4d RBP noise (non-presence channels) | 0.924 | 0.640 | ~0.13 | clean |
| E4d seq mask all / 41 / 101 / 201 | 0.216 / 0.753 / 0.742 / 0.889 | 0.640 | ~0.13 | clean |
| E4e mouse (6 classes, tied with sequence 0.9986) | 0.999 | 0 (no sensors) | 0.791 | sequence |
| E4f CDS / 3UTR / intron / exon / 5UTR / intergenic | 0.795 / 0.747 / 0.658 / 0.600 / 0.825 / 0.636 | 0.758 / 0.703 / 0.502 / 0.564 / 0.655 / 0.178 | ~0.62 | CDS-trained |

Across this broad set the availability conditions — sensor removal, the missing mouse RBP, sparse intergenic coverage — are the ones the anchor controls directly, while the corruption and shuffle conditions are handled empirically.

### 4.6 E6: comparison with task-specific single-modification predictors

We convert the twelve-class output into per-class one-vs-rest scores and keep two evaluations apart. The ranking metrics (AUPR, AUC) use the continuous softmax probability and need no cutoff. The thresholded metrics (MCC, F1) use a per-class threshold that is chosen on the validation set by maximising validation F1 over a fixed grid and then carried unchanged to the test set; a fixed 0.5 cutoff is reported as well. The two conventions sit in separate columns on the same 108,211 test sites.

The reference set covers 2′-O-methylation (the four Nm classes set apart by central base), m1A, m5C, m5U, m6A, m7G, pseudouridine and inosine. m6Am has neither test positives nor a mature dedicated predictor, so it is left out rather than forced into a comparison. The task-specific tools — SRAMP, WHISTLE, m6A-TSHub and deepSRAMP for m6A [14,15,20,21], DeepPromise and the m5C ensemble [16,27], the iRNA, Definer, PIANO, Porpoise, PseUdeep, MU-PseUDeep and Meta-PseU family for pseudouridine and m7G [17,18,19,22,23,24,25,26], and ADAR-GPT for inosine [28] — make up the reference set. They train on different data and build their negatives differently, so they are kept for a future matched-protocol run rather than ranked on published scores.

The m5U row rests on only six positives, so its perfect ranking scores (AUPR = AUC = 1.000) are unstable and one site moves the estimate a lot; its thresholded MCC is only 0.74. Several Nm classes and m7G likewise sit below 250 positives, leaving their per-class estimates with wide uncertainty, and the weakest profile is the small Cm class. The class support is in the table, and the m6Am exclusion is a property of the data.

Table 6. Per-class one-vs-rest performance of ARGF on the internal 108,211-site test set. AUPR and AUC are threshold-free ranking metrics; the validation-threshold columns select each class cutoff on the validation set and apply it unchanged to the test set, while the 0.5 columns use a fixed cutoff.

| Class | n positive | AUPR | AUC | MCC (val) | F1 (val) | MCC (0.5) | F1 (0.5) | Published tools (reference only) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Am | 144 | 0.885 | 0.997 | 0.731 | 0.720 | 0.845 | 0.845 | 2OMe-LM, H2Opred |
| Cm | 148 | 0.636 | 0.998 | 0.595 | 0.582 | 0.585 | 0.586 | 2OMe-LM, H2Opred |
| Gm | 170 | 0.997 | 1.000 | 0.961 | 0.961 | 0.962 | 0.962 | 2OMe-LM, H2Opred |
| Um | 247 | 0.879 | 1.000 | 0.803 | 0.803 | 0.806 | 0.806 | 2OMe-LM, H2Opred |
| m1A | 116 | 0.822 | 0.996 | 0.773 | 0.773 | 0.710 | 0.700 | m1A-Ensem, m1A-pred, DeepPromise |
| m5C | 4588 | 0.998 | 1.000 | 0.988 | 0.988 | 0.986 | 0.986 | m5C-iEnsem |
| m5U | 6 | 1.000 | 1.000 | 0.739 | 0.706 | 0.816 | 0.800 | m5U-HybridNet, m5UPred, DBm5U-Deep |
| m6A | 87939 | 1.000 | 0.999 | 0.978 | 0.996 | 0.976 | 0.996 | m6A-TSHub, SRAMP, WHISTLE, deepSRAMP |
| m6Am | 0 | — | — | — | — | — | — | no mature tool; no test positives |
| m7G | 92 | 0.988 | 1.000 | 0.959 | 0.958 | 0.929 | 0.929 | MCAMEF-BERT, iRNA-m7G |
| Y | 495 | 0.965 | 1.000 | 0.896 | 0.895 | 0.904 | 0.904 | Definer, iRNA-PseU, Meta-PseU, PseUdeep, PIANO, Porpoise |
| AtoI | 14266 | 0.994 | 0.998 | 0.969 | 0.973 | 0.968 | 0.972 | ADAR-GPT, InosinePredict |

### 4.7 E5: robustness, seeds and reproducibility

Past the primary seed 42, the full model is retrained under two more seeds to measure how much it varies from run to run, and under three class-weighting strengths and three gate initialisations to check the mechanism is not tied to one hand-picked setting. The seed analysis reports the mean and population standard deviation across three independent full-scale runs, and each sensitivity point is itself a full-scale run rather than a pilot. The code, the feature pipeline, the memmap conversion and the exact seeds ship in the code package, while the trained checkpoints go in a separate weights package with a manifest of SHA-256 hashes for integrity checks; the compute budget, GPU time and software environment are documented as well. Reproduction needs the external datasets, the listed third-party dependencies and a compatible CUDA environment, all documented alongside the code. The data-leakage checks across window lengths and the limits of external filtering are included in the package.

Table 7. Multi-seed and sensitivity summary (test Macro AUPR). Each sensitivity point is a single full-scale run; only the seed row is averaged over independent runs.

| Factor | Values and per-value Macro AUPR | Summary | Reading |
| --- | --- | --- | --- |
| Random seed | 42: 0.9300; 17: 0.9306; 73: 0.9269 | 0.9291 ± 0.0016 (mean ± SD) | Tight spread (SD ≈ 0.17% of the mean); the headline performance is reproducible across seeds. |
| Class-weight power | 0: 0.9144; 0.5: 0.9276; 1: 0.9148 | best at 0.5 | Moderate reweighting helps the rare classes and the macro metric; both no weighting and aggressive weighting are lower, so the choice matters but all configurations stay above 0.91. |
| Gate init logit | −3: 0.9327; −2: 0.9143; −1: 0.9268 | range 0.9143–0.9327 | Single runs vary with initialisation; the −2 run is the low point. No run leaves the top tier, but the magnitude of a single run is not initialization-free, which is why the seed-averaged row is the primary evidence. |

*Why the seed-42 score differs between E1 and E5.* The E1 value 0.9241 and the E5 value 0.9300 are two distinct checkpoints from two independent training processes, not two measurements of the same model. The E1 run ended at epoch 21 and kept its epoch-13 checkpoint (validation Macro AUPR 0.8669; SHA-256 prefix 3b13c993). The E5 seed-42 run ended at epoch 28 and kept its epoch-20 checkpoint (validation 0.8742; SHA-256 prefix 9810d94e), a test gap of 0.0059. Under the legacy seeding, deterministic CUDA algorithms were not switched on, so processes sharing the nominal seed 42 could still run through nondeterministic GPU operations and early-stop at different epochs. The current runner enables deterministic cuDNN and deterministic algorithms. These two historical checkpoints are kept and audited rather than overwritten, and neither is presented as the one true seed-42 result. The full hashes and epochs are recorded in the checkpoint audit that ships with the code package.

## 5. Discussion

### 5.1 When availability gating is useful

The mechanism pays off under one fairly specific condition, which the data happen to meet: a strong anchor is always there, while the auxiliary evidence is sparse and uneven. In that setting the deterministic anchor removes an auxiliary contribution exactly where no evidence exists, and the learned gate tunes it everywhere else. The gain shows up most clearly across genomic regions and the sensor-subsetting runs, where RBP coverage moves by orders of magnitude. When every modality is complete and equally informative the framework has less to add. The anchor simply stays open everywhere and the problem collapses back into ordinary learned fusion.

### 5.2 What the gate does not do

The gate is an internal learned conditional weight, not a causal reliability estimate. The RBP analysis is observational with no intervention, so the reading is that site-matched RBP features add predictive information, not that RBP binding causes a modification. The anchor also does not catch evidence that is present but misleading: shuffled or corrupted inputs keep the anchor open, and the pilot runs show the gate alone does not flag that case. Shuffled inputs do shave a little off performance, which suggests the model uses genuine evidence, but not that it performs automatic noise suppression.

### 5.3 Structure and the limits of derived features

The predicted structure is computed from the same sequence that drives the anchor, so it is not an independent source, and under the current feature construction it shows no consistent independent gain. The result stays tied to that construction: once the multi-length sequence is available, RNAfold-derived local pairing features do not add a reliable independent signal. It does not say RNA structure is unrelated to modification, only that this representation does not help on top of the sequence.

### 5.4 External transfer and negative transfer

The external classes that do not improve are better read as feature and coverage drift than as some general failure. The external RBP features share the same feature space but differ in coverage, so the low-coverage samples are exactly where the gate ought to move down, and whether it does is the empirical result reported in E3. The limits of the external filtering, including the residual cross-partition similarity at longer windows, are reported in the leakage audit.

### 5.5 Limitations and future work

The mouse partition is a site-level stratified split rather than a cluster split, because the species has no cluster identifiers, so the cross-species estimates may be more optimistic than the cluster-controlled human ones. The cross-species run also lacks matched mouse RBP sensors, which is why its RBP gate is closed; adding matched sensors would let us test the full three-modality model in a second species. The cluster control is exact at 41 nt, but it does not make the longer windows independent. The audit finds no exact duplicate 101/201-nt sequences, yet a large share of test sites have a training neighbour within the window radius: 0.321 within 20 nt, 0.638 within 50 nt and 0.809 within 100 nt. The internal estimates are therefore 41-nt cluster-controlled with flanking context that may overlap, and the same 41-nt filtering bounds the external-set removal. Finally, the anchor is defined for a presence channel specific to this sensor family, and extending it to modalities without a natural presence signal would call for a different, equally testable definition.

## 6. Conclusion

We presented ARGF, a residual information-fusion framework that keeps a strong anchor as its prediction base and adds each auxiliary modality through an interaction-driven gate. Pairing a learned gate with a deterministic, parameter-free availability anchor lets the model close an auxiliary channel exactly when its evidence is gone and hand control back to the learned part when evidence is present. On the RNA modification task, the controlled comparisons against standard fusion rules, an external benchmark, a second species and held-out regions show where the mechanism helps and where it simply acts like ordinary fusion: the gated model clears the sequence-only anchor internally (0.924 vs 0.884) and reaches 0.815 on the distribution-shifted external set, while staying statistically tied with the strongest baselines and falling back to ordinary fusion when all modalities are complete. The wider point is a methodological one. Reliability in fusion is better operationalised narrowly and in a way you can verify, here as evidence availability, than asserted as a general property of a learned gate.

## References

[1] Van Nostrand, E. L., Pratt, G. A., Shishkin, A. A., et al. Robust transcriptome-wide discovery of RNA-binding protein binding sites with enhanced CLIP (eCLIP). Nature Methods, 2016, 13(6): 508-514.

[2] Lorenz, R., Bernhart, S. H., Honer Zu Siederdissen, C., et al. ViennaRNA Package 2.0. Algorithms for Molecular Biology, 2011, 6: 26. https://doi.org/10.1186/1748-7188-6-26

[3] Srivastava, R. K., Greff, K., Schmidhuber, J. Training Very Deep Networks (Highway Networks). Advances in Neural Information Processing Systems 28, 2015. arXiv:1505.00387.

[4] Arevalo, J., Solorio, T., Montes-y-Gomez, M., Gonzalez, F. A. Gated Multimodal Units for Information Fusion. 2017. arXiv:1702.01992.

[5] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention Is All You Need. Advances in Neural Information Processing Systems 30, 2017: 5998-6008.

[6] He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2016: 770-778.

[7] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. Proceedings of the 34th International Conference on Machine Learning, PMLR 70, 2017: 1321-1330.

[8] RMBase v3.0: a comprehensive database for RNA modifications and modification-mediated regulatory relationships. Nucleic Acids Research, 2024, 52(D1). https://doi.org/10.1093/nar/gkad1070

[9] Luo, T., et al. NaRMBench: a benchmark for RNA modification site prediction. Nature Methods, 2025. https://doi.org/10.1038/s41592-025-02974-y

[10] Fu, L., Niu, B., Zhu, Z., Wu, S., Li, W. CD-HIT: accelerated for clustering the next-generation sequencing data. Bioinformatics, 2012, 28(23): 3150-3152. https://doi.org/10.1093/bioinformatics/bts565

[11] Steinegger, M., Soding, J. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nature Biotechnology, 2017, 35(11): 1026-1028. https://doi.org/10.1038/nbt.3988

[12] Efron, B. Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics, 1979, 7(1): 1-26. https://doi.org/10.1214/aos/1176344552

[13] Benjamini, Y., Hochberg, Y. Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. Journal of the Royal Statistical Society: Series B, 1995, 57(1): 289-300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

[14] Zhou, Y., Zeng, P., Li, Y., Zhang, Z., Cui, Q. SRAMP: prediction of mammalian N6-methyladenosine (m6A) sites based on sequence context. Nucleic Acids Research, 2016, 44(10): e91. https://doi.org/10.1093/nar/gkw104

[15] Chen, K., Wei, Z., Zhang, Q., et al. WHISTLE: a high-accuracy m6A-methylation site prediction engine based on the combination of sequence and genomic features. Nucleic Acids Research, 2019, 47(7): e41. https://doi.org/10.1093/nar/gkz074

[16] Chen, Z., Zhao, P., Li, F., et al. Comprehensive review and assessment of computational methods for predicting RNA post-transcriptional modification sites from RNA sequences (DeepPromise). Briefings in Bioinformatics, 2020, 21(5): 1676-1686. https://doi.org/10.1093/bib/bbz112

[17] Chen, W., Feng, P., Yang, H., Ding, H., Lin, H. iRNA-PseU: identifying RNA pseudouridine sites. Molecular Therapy - Nucleic Acids, 2016, 5: e332. https://doi.org/10.1038/mtna.2016.37

[18] Chen, W., Feng, P., Yang, H., et al. iRNA-m7G: identifying N7 -methylguanosine sites by fusing multiple features. Molecular Therapy - Nucleic Acids, 2019. PMCID: PMC6796804.

[19] Definer: a deep learning approach for accurate pseudouridine site prediction across species. PLOS ONE, 2025. https://doi.org/10.1371/journal.pone.0320077

[20] Song, B., et al. m6A-TSHub: unveiling the context-specific m6A methylation and m6A-affecting mutations in 23 human tissues. Genomics, Proteomics and Bioinformatics, 2023, 21(4): 678-694. https://doi.org/10.1016/j.gpb.2022.09.001

[21] Fan, R., Cui, C., Kang, B., Chang, Z., Wang, G., Cui, Q. A combined deep learning framework for mammalian m6A site prediction (deepSRAMP). Cell Genomics, 2024. https://doi.org/10.1016/j.xgen.2024.100697

[22] PIANO: a web server for pseudouridine-site identification and functional annotation. Frontiers in Genetics, 2020, 11: 88. https://doi.org/10.3389/fgene.2020.00088

[23] Li, Y., et al. Porpoise: a new approach for accurate prediction of RNA pseudouridine sites. Briefings in Bioinformatics, 2021, 22(6): bbab245. https://doi.org/10.1093/bib/bbab245

[24] Zhuang, Z., et al. PseUdeep: RNA pseudouridine site identification with deep learning algorithm. Frontiers in Genetics, 2021, 12: 773882. https://doi.org/10.3389/fgene.2021.773882

[25] MU-PseUDeep: a deep learning method for prediction of pseudouridine sites. Computational and Structural Biotechnology Journal, 2020, 18: 1877-1883. https://doi.org/10.1016/j.csbj.2020.07.010

[26] Suto, T., Harun-Or-Roshid, M., Kurata, H. Meta-PseU: a meta-classifier for robust prediction of RNA pseudouridine modification sites from long sequences. Computer Methods and Programs in Biomedicine, 2026, 286. PMID: 42561589.

[27] Alarfaj, B. A., et al. m5C-iEnsem: 5-methylcytosine sites identification through ensemble models. Bioinformatics, 2025, 41(1): btae722. https://doi.org/10.1093/bioinformatics/btae722

[28] Rosenwasser, et al. ADAR-GPT: a continually fine-tuned language model for predicting A-to-I RNA editing sites. Proceedings of the National Academy of Sciences, 2025. https://doi.org/10.1073/pnas.2529073123
