# D9 final results and presentation prep (Dominoes, workstream D)

Written 2026-12-07 from the committed results at 3fccc26. No new experiments were run.

**Sources:**
- `results/dominoes_dynamics/e20/` (all 15 dynamics runs on the common 29-epoch E20 schedule);
- `dyn_*/final_check.json`;
- `results/dominoes_dynamics/p0/`;
- `results/dominoes/` (the Figure 2 reproduction);
- `results/dominoes_dynamics/stage0/` (epoch 0).

**Conventions:**
- All numbers are worst-group test accuracy (WGA) in %.
- "±" is the standard deviation over 3 seeds; pp means percentage points.
- p-values come from one-sample or Welch t-tests on 3 seeds. With n = 3 they are weak evidence: read them as a rough guide, not proof.

## 0. The setup in one paragraph

Each Dominoes image stacks two pictures:
- The **top** is an MNIST digit (0 or 1). This is the *spurious* feature.
- The **bottom** is the *core* feature, which decides the label. For MNIST–CIFAR it is an automobile or a truck.

In training the digit agrees with the label in p = 100%, 99% or 95% of the images. A ResNet-20 is trained for 500 epochs.

Four measurements:
- **Original**: the trained network's own WGA.
- **Core-Only**: Original with the digit blanked at test time.
- **Decoded**: DFR. Freeze the network, then refit only a sparse logistic-regression last layer on a group-balanced validation set.
- **Optimal / Core-Only training**: a network trained and tested on core-only images.

**Extension.** We apply the same DFR to weight snapshots taken *during* training, including epoch 0 (random initialization). This measures how much core information is linearly decodable at each point.

## 1. Final numbers

### 1.1 Multi-seed dynamics, MNIST–CIFAR (3 seeds each, E20 schedule)

| setting | Decoded(0) | Decoded(500) | gain | t50 | t90 | t90_stable | Original(500) |
|---|---|---|---|---|---|---|---|
| Core-Only training | 62.0 ± 3.2 | 93.3 ± 0.1 | +31.3 ± 3.1 | 3.7 ± 2.3 | 13.3 ± 5.8 | 40 ± 52 | 92.4 ± 0.8 (Optimal) |
| p = 95% | 58.3 ± 5.1 | 89.5 ± 1.3 | +31.1 ± 3.9 | 6.7 ± 2.9 | 53.3 ± 11.5 | 100 ± 87 | 55.0 ± 1.9 |
| p = 99% | 59.9 ± 4.4 | 86.8 ± 0.4 | +26.9 ± 4.6 | 53.3 ± 30.6 | 260 ± 35 | 320 ± 35 | 0.1 ± 0.1 |
| p = 100% | 59.0 ± 3.6 | 56.2 ± 5.2 | −2.8 ± 7.5 | — | — | — | 0.0 |
| MNIST–Fashion p = 100% | 88.1 ± 1.6 | 93.1 ± 0.8 | +5.0 ± 2.3 | 23 ± 15 | 373 ± 31 | 380 (1 of 3 seeds) | 0.0 |

**Notes on the table:**
- The Core-Only row uses `optimal_decoded` (DFR on the core-only-trained network). Its last column is that network's own WGA.
- t50 and t90 are the first evaluated epoch at which 50% or 90% of the final gain is reached.
- t90_stable additionally requires G ≥ 0.9 at that epoch and the next 3 evaluated epochs. Two Fashion seeds reach 90% only within the last few evaluations, so their t90_stable is undefined.
- At CIFAR 100% the gain is ≈ 0, so t50 and t90 are meaningless. Two seeds give t = 1 because of noise; seed 1 is undefined because its gain is negative.

**Per seed:**

| setting | gain (seeds 1, 2, 3) | t90 (seeds 1, 2, 3) |
|---|---|---|
| Core-Only | +28.2, +31.2, +34.4 | 20, 10, 10 |
| 95% | +28.4, +29.4, +35.6 | 60, 60, 40 |
| 99% | +22.4, +26.8, +31.6 | 240, 240, 300 |
| 100% | −11.4, +2.6, +0.4 | |
| Fashion 100% | +6.6, +2.4, +6.0 | 380, 400, 340 |

**Mean Decoded curve over time (MNIST–CIFAR):**

| epoch | 0 | 1 | 5 | 10 | 20 | 60 | 100 | 200 | 300 | 500 |
|---|---|---|---|---|---|---|---|---|---|---|
| Core-Only | 62.0 | 76.6 | 89.4 | 90.1 | 90.5 | 90.9 | 91.3 | 91.5 | 92.3 | 93.3 |
| 95% | 58.3 | 64.5 | 78.6 | 83.1 | 83.8 | 87.5 | 87.9 | 89.5 | 89.4 | 89.5 |
| 99% | 59.9 | 61.5 | 66.1 | 67.3 | 71.3 | 76.4 | 75.8 | 80.7 | 84.5 | 86.8 |
| 100% | 59.0 | 61.8 | 62.4 | 62.9 | 62.2 | 58.9 | 58.3 | 58.5 | 60.2 | 56.2 |

**Mean Original curve over time:**
- 95% climbs slowly: 3.3 at epoch 5, 22 at epoch 10, 38 at epoch 60, 48 at epoch 300 and 55 at epoch 500.
- 99% never exceeds 1.3; 100% stays at 0.
- **Spurious decodability** (the digit, read by DFR): 97–98% at epoch 0, about 99.8% from epoch 1 onwards, in every setting.

### 1.2 Epoch 0 vs epoch 500 with the Figure 2 runs (3 seeds; the data behind slide 2)

| pair | p | Decoded(0) | Decoded(500) | gain | per-seed gain | p-value (gain ≠ 0) |
|---|---|---|---|---|---|---|
| MNIST–CIFAR | 100% | 59.0 ± 3.6 | 58.9 ± 3.9 | −0.1 ± 4.6 | −0.6, −4.4, +4.8 | 0.98 |
| MNIST–CIFAR | 99% | 59.9 ± 4.4 | 86.8 ± 0.9 | +26.9 ± 4.7 | +22.0, +27.4, +31.4 | 0.010 |
| MNIST–CIFAR | 95% | 58.3 ± 5.1 | 91.1 ± 0.2 | +32.7 ± 4.9 | +29.8, +30.0, +38.4 | 0.007 |
| MNIST–Fashion | 100% | 88.1 ± 1.6 | 92.9 ± 1.4 | +4.9 ± 2.9 | +7.2, +1.6, +5.8 | 0.10 |
| MNIST–Fashion | 99% | | | +4.6 ± 1.4 | | 0.03 |
| MNIST–Fashion | 95% | | | +7.3 ± 1.3 | | 0.01 |
| MNIST–MNIST | 100% | 87.8 ± 4.1 | 99.6 ± 0.3 | +11.8 ± 3.8 | +11.3, +8.3, +15.9 | 0.03 |

### 1.3 Decoder noise (P0) and run-to-run reproducibility

**Decoder noise**, total sd of one Decoded number (test bootstrap plus a refit on resampled validation data):

| setting | mean | range |
|---|---|---|
| CIFAR 100% | 2.1–2.7 pp | 1.5–3.1 |
| CIFAR 99% | 1.5–1.8 pp | 0.8–2.5 |
| Fashion 100% | 1.2–1.7 pp | 0.7–3.2 |

The test-bootstrap part alone is 0.8–2.2 pp.

**Same-seed reruns.** Each dynamics run is a second, independent training run with the same seed and configuration as the matching Figure 2 run. Training is not bit-identical on GPU.

Epoch-500 Decoded, dynamics run minus Figure 2 run:

| setting | differences (seeds 1, 2, 3) |
|---|---|
| CIFAR 100% | −10.8, +7.0, −4.4 |
| CIFAR 99% | +0.4, −0.6, +0.2 |
| CIFAR 95% | −1.4, −0.6, −2.8 |
| Fashion 100% | −0.6, +0.8, +0.2 |

- All 15 `final_check.json` files report `weights_equal = true` (the final checkpoint equals the epoch-500 snapshot) and `metrics_equal = true`.
- Original and Core-Only agree exactly at 100% and 99%.
- At 95% and for Core-Only training, Original differs by up to 2.8 pp. The model's own Core-Only metric differs by up to 17 pp at 95%, because that metric is unstable at 95%.

**Feature diagnostics (P0; seed 1 over time, all 3 seeds at epoch 500):**

| | var_frac_core at epoch 0 | var_frac_core at epoch 500 |
|---|---|---|
| CIFAR 100% | 0.012 | 2e-6 to 1.6e-5, i.e. a 1,000× to 10,000× collapse |
| CIFAR 99% | 0.014 | 0.012–0.014 (kept) |
| Fashion 100% | 0.091 | 0.010–0.013 |

- **Definitions.** var_frac_core is the fraction of feature variance explained by the core label, averaged over dimensions, measured on the balanced validation set. var_frac_spurious is the same for the digit.
- var_frac_spurious rises from about 0.17 to 0.998 (CIFAR 100%), 0.95–0.97 (CIFAR 99%) and 0.98 (Fashion 100%).
- Effective rank falls from about 1.3 to about 1.00–1.02. The features become almost one-dimensional.
- Weight norm ‖W‖ shrinks from 45.5 to 3.4–3.9 (weight decay).
- Linear CKA to the initial features is about 0.2 for CIFAR and 0.39 for Fashion.
- At CIFAR 100% the DFR fit often needs weak regularization (C = 100–1000) and about 80 s per fit, against under 20 s at 99%. Both are consistent with a tiny signal.

## 2. Answers to the research questions

**Q1. How much core information is linearly decodable from a randomly initialized network?**

A lot.

| pair | DFR on random weights (100%) |
|---|---|
| MNIST–CIFAR | 59.0 ± 3.6 |
| MNIST–Fashion | 88.1 ± 1.6 |
| MNIST–MNIST | 87.8 ± 4.1 |

- Across all 12 CIFAR initializations the range is 52–65.
- The digit is about 97–98% decodable at initialization too.
- *Supported:* a fixed random ResNet-20 plus a trained linear readout already separates the core classes well above chance (50%).

**Q2. How does core decodability evolve during training?**

It depends on the correlation.
- **Core-Only training:** a fast rise. 89% by epoch 5, 90% of the gain by epoch 13 ± 6, then slow gains to 93.3.
- **95%:** fast, but slower than Core-Only. t90 = 53 ± 12; final 89.5.
- **99%:** a slow, steady climb that continues long after the training set is fit. Training WGA is about 100% from about epoch 200, yet t90 = 260 ± 35 and the final value is 86.8.
- **100% CIFAR:** flat around 56–63 with a slight downward drift. The mean goes from 59.0 at epoch 0 to 56.2 at epoch 500, which is not significant.
- **100% Fashion:** a small, late rise (+5.0 ± 2.3, t90 ≈ 373).
- *Supported:* the ordering of speed, Core-Only < 95% < 99% in t90. Welch p = 0.013 (Core-Only vs 95%) and p = 0.005 (95% vs 99%).
- *Supported:* the ordering of extent. 93.3 vs 89.5 (p = 0.04) vs 86.8 (95% vs 99%: p = 0.06).

**Q3. Does a perfect spurious correlation stop core-feature learning, and does that depend on the dataset?**

- **MNIST–CIFAR: yes, effectively.** The gain from training is −0.1 ± 4.6 pp (Figure 2 runs) and −2.8 ± 7.5 pp (independent dynamics runs). Compare +27 to +33 pp at 99% and 95%.
- **MNIST–Fashion: mostly.** A small positive gain, +4.9 ± 2.9 and +5.0 ± 2.3. All 6 runs are positive, but each set of 3 alone is only p ≈ 0.06–0.10.
- **MNIST–MNIST: no.** +11.8 ± 3.8, endpoints only, with no dynamics runs.
- *Supported:* there is a dataset dependence, and CIFAR is the extreme case.
- *Hypothesis:* the order MNIST > Fashion > CIFAR reflects how much the core image shares low-level features with the digit (H3), or how easy the core task is for the random features. We did not test this directly.

**Q4. How does lowering the correlation from 100% to 99% and 95% change the speed and extent of core learning?**

- Going from 100% to 99%, a mere 1% of training images with a conflicting digit is enough to switch core learning on: about +27 pp.
- Going from 99% to 95% makes it about 5× faster (t90 260 → 53) and slightly higher (86.8 → 89.5).
- It also lets the model *use* the core feature: Original WGA is 55.0 at 95% against 0.1 at 99%.
- *Supported* across 3 seeds with clear margins. We have only 3 values of p, so we cannot claim a functional form (e.g. log-linear).

**Q5. How does training with spurious features compare with Core-Only training?**

Core-Only training is the ceiling.
- Speed: t90 13 vs 53 (95%) vs 260 (99%).
- Final decodability: 93.3 vs 89.5 vs 86.8.
- So even a 95% correlation slows core learning about 4× and leaves a 3.8 pp deficit. At 99% the deficit is 6.5 pp.
- The core-only model's own WGA is 92.4, close to its decoded 93.3. With spurious features, the gap between Decoded and Original is 34.5 pp at 95% and 86.7 pp at 99%.

**Q6. Are the differences consistent across seeds and larger than the decoder noise?**

Yes for everything except CIFAR 100%.
- The gains at 95%, 99% and Core-Only (+27 to +31 pp) are about 10× the decoder sd (1–3 pp), with every seed in the same direction.
- t90 orderings hold seed by seed: every 95% seed is faster than every 99% seed.
- At CIFAR 100% the *mean* gain is ≈ 0, but individual runs move by ±5–11 pp. That is larger than decoder noise.
  - The same seed's two training runs end 10.8 pp apart (51.2 vs 62.0). That is about 4 total sd, so the difference is real and is not decoder noise.
  - The decline in seed 1, 62.6 → 51.2, exceeds noise. It does not replicate in seeds 2 and 3 (+2.6, +0.4).

**Q7. What do these findings mean for the paper?**

- **Strength.** The paper's core claim holds, and our extension strengthens it at 95–99%. The network *learns* core information it does not *use*: at 99%, Decoded is 86.8% while Original is 0.1%. That gain is learned during training, not inherited from initialization.
- **Limitation of the paper's evidence at 100%.** "Decoded recovers 58.9% on MNIST–CIFAR at 100%" is mostly the readout of *random* features: training adds nothing. For CIFAR at 100%, DFR's high Decoded number does not show that ERM learned the core feature. The right comparison is the epoch-0 baseline, which the paper does not report.
- **Nuance.** Fashion and MNIST at 100% do learn some core information (+5 and +12 pp), so "100% blocks learning" is not universal.

## 3. Unexpected findings and explanations

1. **Same-seed reruns disagree at CIFAR 100%** (−10.8, +7.0, −4.4 pp), but agree within 3 pp everywhere else.
   - Their training trajectories are nearly identical: validation WGA differs by at most 0.4 pp, and Original and Core-Only are identical.
   - *Explanation, strongly suggested by P0:* at CIFAR 100% the core label explains only about 10⁻⁵ of the feature variance. The features have collapsed onto the digit direction (effective rank ≈ 1.00).
   - Whatever core signal survives sits in near-null directions. Its strength depends on tiny numerical differences, so non-deterministic GPU kernels change Decoded by up to 11 pp.
   - At 99%, var_frac_core stays at about 0.013 and reruns agree within 0.6 pp.
   - This explains the pilot's "51.2 vs 62.0" puzzle. It was not a bug: `weights_equal` and `metrics_equal` are true in every run.
2. **Decoded keeps rising at 99% after the training set is fit** (about epoch 200 → 500). This is consistent with slow learning from the rare minority examples late in the cosine schedule.
   - *Hypothesis:* minority examples keep a non-zero loss gradient that slowly builds core directions. We did not test this.
3. **Fashion 100% gains late** (t90 ≈ 373, small gain), unlike the early gains at 95%. With a 5 pp gain and 1–2 pp noise, G(t) is noisy, so t90 for Fashion is imprecise.
4. **The pre-registered "early core criterion"** turned out uninformative (§12) and is not used.
5. **Weight decay.** ‖W‖ shrinks 13×, and at CIFAR 100% var_frac_core collapses 1000×.
   - This is *consistent with* H2: weight decay erodes unused features.
   - We did not run the control (training without weight decay), so H2 remains a hypothesis.

## 4. Supported conclusions vs hypotheses

**Supported (3 seeds, effects well above noise):**
- Q1: large core decodability at initialization.
- The ordering of speed and extent: Core-Only > 95% > 99% ≫ 100% for CIFAR.
- Zero average gain at CIFAR 100%.
- Learning without use at 99%.
- High rerun sensitivity, specific to CIFAR 100%.
- The collapse of core variance at CIFAR 100% (measured), as opposed to its preservation at 99%.

**Hypotheses (not tested):**
- H2, weight-decay erosion.
- H3, the dataset order comes from feature sharing with the digit.
- A causal link from the variance collapse to rerun instability (the correlation is clear, the mechanism is not shown).
- Whether the trends hold for other architectures or for pretrained networks (the paper's main use case).

## 5. Slide changes (the Slides artifact "EECS 553: Dominoes slides")

- **Slide 1 (reproduction):** visible content unchanged. Speaker notes shortened to about 150 words.
- **Slide 2 (initialization):**
  - Figure unchanged: it was already 3-seed.
  - The takeaway now ends "at 100%, training adds about 0 pp (vs. +27 to +33 pp at 99% and 95%)".
  - Notes rewritten (about 120 words). They now mention the independent rerun (−2.8 ± 7.5).
- **Slide 3 (dynamics):** rebuilt with the final results.
  - New figure: a text-free SVG with labels in the deck's font.
    - Left: mean ± sd Decoded curves for Core-Only, 95%, 99% and 100% (MNIST–CIFAR, 3 seeds), on a square-root epoch axis, with dots at t90.
    - Right: the model's own WGA.
  - New takeaway ("Weaker shortcut, faster learning").
  - The "Preliminary: seed 1 only" box is replaced by "3 seeds per setting".
  - New caption and notes.
  - Figure generator: `dominoes/make_slide_figures.py`; outputs in `results/dominoes_dynamics/slides/`.
- **Speaking time:** about 455 words of notes in total, roughly 3–3.3 min.

## 6. Plain-English explainer

**The idea being tested.** A neural network trained on biased data may learn the "right" feature (the car or truck) internally but rely on the shortcut (the digit) when it decides. DFR tests this: keep everything the network computed, and only retrain the final decision on balanced data. If that works, the right feature was there all along.

**Q1 (initialization).**
- *Tested:* the same DFR test on a network that has learned nothing (random weights).
- *Found:* it already scores 59% on cars vs trucks, and 88% on the easier datasets.
- *Why it matters:* a high DFR score after training does not mean training produced the feature. You have to subtract what was there for free.

**Q2 and Q4 (dynamics and correlation strength).**
- *Tested:* the DFR test at 29 points during training, at different shortcut strengths.
- *Found:* the weaker the shortcut, the faster and further the car-vs-truck information grows. Without a shortcut it saturates in about 13 epochs; at 95% in about 53; at 99% in about 260. With a perfect shortcut it never grows.
- *Why it matters:* even rare counter-examples (1%) are enough to make the network learn the real feature. A perfect shortcut removes every incentive to learn it.

**Q3 (dataset dependence).**
- *Found:* with a perfect shortcut, CIFAR gains nothing, Fashion gains a little (+5) and MNIST gains more (+12).
- *Why it matters:* whether a perfect shortcut blocks learning depends on the data, so one dataset cannot settle the general claim.

**Q5 (comparison with Core-Only).**
- *Found:* a network trained without the shortcut learns fastest and best (93%). Spurious features always slow learning and cap it lower.

**Q6 (reliability).**
- *Found:* the differences are 10× bigger than the measurement noise and hold in every seed.
- *The exception:* at CIFAR 100%, two runs of the same seed can differ by 11 points. There the car-vs-truck signal is a vanishing sliver of what the network represents, so tiny numerical differences decide what survives.

**Q7 (what it means).**
- The paper is right that networks learn features they do not use, and our curves show this happening during training at 95–99%.
- But its headline 100% CIFAR number mostly measures random features. Fixing this only needs an epoch-0 baseline.

## 7. Likely questions and suggested answers

1. **"Isn't 59% at initialization just chance plus overfitting the validation set?"**
   - Chance is 50%. The decoder is fit on the validation set and evaluated on the separate test set: 500 images per group, with a bootstrap sd of about 2 pp.
   - 59 ± 3.6 is consistently above 50 across 12 initializations (range 52–65).
   - Random convolutional features are known to be linearly informative.
2. **"Why worst-group accuracy rather than mean accuracy?"**
   - It is the paper's metric, and it is the group the shortcut hurts.
   - Mean decoded accuracy moves the same way. For seed 1, epoch 0 → 500: CIFAR 99% goes 65.3 → 88.1, and CIFAR 100% goes 66.9 → 61.5.
3. **"How do you know the 100% CIFAR decline is not real?"**
   - The mean over 3 seeds is −2.8 ± 7.5 (p = 0.59), and only seed 1 declines.
   - Same-seed reruns differ by up to 11 pp, so a single run's trajectory is not reliable at this setting.
4. **"Could weight decay be removing the core features?"**
   - Possibly. The core variance fraction collapses about 1000× at 100% while the weights shrink 13×.
   - But we did not run the no-weight-decay control, so it is a hypothesis.
5. **"Why the square-root axis?"**
   - Most of the change at 95% and Core-Only happens in the first 20 epochs. A linear axis would hide it.
6. **"Why does 99% keep improving after 100% training accuracy?"**
   - The cross-entropy loss on the rare minority examples stays positive, so gradients keep refining the features. This is a hypothesis we did not test.
7. **"Does this generalize to real data (Waterbirds, CelebA)?"**
   - Not tested. Those use ImageNet-pretrained networks, where the epoch-0 features are far stronger, so a pretrained baseline is the right analogue.
   - Our teammates' reproductions use pretrained ResNet-50s.
8. **"Is the epoch-0 baseline new?"**
   - We have not found it in Kirichenko et al. 2023.
   - Izmailov et al. (NeurIPS 2022) study feature learning under spurious correlations. We have not completed a full novelty check, so we present it as "beyond the paper", not "first ever".
9. **"Why are your Original and Core-Only numbers below the paper's at 99% and 95% in some settings?"**
   - Unresolved. Decoded matches the paper within about 6 pp in all 9 settings.
   - Likely causes are differences in training details the paper does not specify (augmentation, early stopping or model selection).
10. **"How was DFR tuned?"**
    - ℓ1 logistic regression on the 64-d penultimate features.
    - C chosen from {0.1, 10, 100, 1000} on half of the balanced validation set.
    - The same procedure at every epoch.

## 8. Limitations to state

- **Seeds:** 3 seeds per setting, so the p-values are coarse. Fashion 100% has a borderline gain.
- **Coverage:** dynamics only for MNIST–CIFAR (4 settings) and Fashion 100%. MNIST–MNIST and the Fashion 95%/99% settings have endpoints only.
- **Model:** one architecture (ResNet-20), trained from scratch, with one optimizer and schedule (SGD, cosine, wd 1e-3).
- **Schedule:** 29 evaluation epochs. t50 and t90 are quantized to the schedule (e.g. Core-Only t90 ∈ {10, 20}).
- **Noise:** decoder noise was measured on seed 1 snapshots and the epoch-500 runs, not at every point.
- **Mechanisms:** H2 and H3 remain untested.
- **Novelty:** the check (especially against Izmailov et al. 2022) is incomplete.
- **Reproduction:** the gap in Original and Core-Only at 99% and 95% is unresolved.

## 9. The strongest new contribution

Adding an **untrained-network baseline and a training-time trajectory** to the DFR test changes how its results should be read.
- At 95–99% correlation, ERM really does learn core features it never uses: +27 to +31 pp over initialization, while its own WGA stays near 0 at 99%.
- The amount and speed of this learning fall steeply as the shortcut strengthens (t90: 13 → 53 → 260 epochs).
- At a perfect correlation on MNIST–CIFAR, training adds nothing. DFR's 59% there is just the readout of random features.

## 10. Remaining presentation tasks

- Look through slides 2–3 in the deck viewer (layout was checked in a local render, not in the final viewer).
- Copy the three slides into the group deck. Do not touch the teammates' slides.
- Rehearse once with a timer (target about 3 min) and trim the slide 3 notes if needed.
- The older Docs artifact "Dominoes slides: speaker notes, number checks and suggested edits" still contains the preliminary (seed 1) numbers. Use this file instead.
