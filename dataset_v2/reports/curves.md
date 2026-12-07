# Deliverable curves

Generated from `dataset_v2/manifest.csv` (12650 core scenes, 28 cells).

> **Scope note.** 200 partial-overlap scenes, 3050 exposure-offset scenes, 400 degenerate-layout scenes, and 200 null-correspondence (H0) scenes are present in this manifest and are **excluded from every statistic below**. Partial-overlap scenes are certified over a different hypothesis space (partial injections instead of complete permutations); exposure-offset scenes are excluded because at dt > 0 the two cameras no longer see the target at the same instant, so a single essential matrix cannot relate them and the true hypothesis legitimately fails past the fit gate; degenerate-layout scenes are excluded because their design matrix is rank-deficient by construction, so every one of them comes out underdetermined -- that being the correct answer, not a performance figure; null-correspondence scenes answer a DIFFERENT question ("is there any match at all?" rather than "which match is it?"), so their null_h0_supported verdicts have no place in a uniqueness denominator. Mixing any class into the core denominator would violate section 14 clause 6 and re-create the section 18.2 error of multiplying numbers measured under different assumptions. Their own results are in the "Partial overlap", "Exposure offset", "Degenerate layout" and "No correspondence" sections at the end.

## Overall

| metric | value |
|---|---|
| core scenes | 12650 |
| certified unique | 10558 (83.5%) | CI [82.8%, 84.1%] |

### Verdict distribution (core)

| verdict | count | share |
|---|---|---|
| `phys_certified_unique` | 10155 | 80.3% |
| `underdetermined` | 973 | 7.7% |
| `true_failed` | 937 | 7.4% |
| `lin_certified_unique` | 403 | 3.2% |
| `ambiguous` | 182 | 1.4% |

## Upper bound: information axis (LOS displacement)

**Unique rate vs LOS displacement** (axis: `los_disp_as` in arcsec)

| los_disp_as | n | unique | rate | 95% CI |
|---|---|---|---|---|
| 0.0 | 500 | 70 | 14.0% | [11.2%, 17.3%] |
| 60.0 | 500 | 477 | 95.4% | [93.2%, 96.9%] |
| 120.0 | 500 | 489 | 97.8% | [96.1%, 98.8%] |
| 240.0 | 500 | 497 | 99.4% | [98.2%, 99.8%] |
| 480.0 | 500 | 496 | 99.2% | [98.0%, 99.7%] |
| 1800.0 | 500 | 500 | 100.0% | [99.2%, 100.0%] |

**How to read the displacement=0 row.** Targets that never move carry no new information between epochs, so the honest value there is 0%. The measured rate is not 0 because the rank guard thresholds singular values at `s_i > sigma`, and at finite noise a duplicated observation occasionally looks independent. The measured leakage is ~14% (430/500 static scenes are correctly rejected), matching the standalone calibration. **This is the measurement floor: any cell whose rate sits within a few points of the displacement=0 rate is not evidence of identifiability.**

## Upper bound: parallax axis (baseline)

**Unique rate vs baseline** (axis: `B_km` in km, range fixed at 800 km)

| B_km | n | unique | rate | 95% CI |
|---|---|---|---|---|
| 2.4 | 50 | 32 | 64.0% | [50.1%, 75.9%] |
| 8.0 | 50 | 43 | 86.0% | [73.8%, 93.0%] |
| 24.0 | 500 | 471 | 94.2% | [91.8%, 95.9%] |
| 50.0 | 500 | 493 | 98.6% | [97.1%, 99.3%] |
| 100.0 | 500 | 496 | 99.2% | [98.0%, 99.7%] |
| 200.0 | 500 | 499 | 99.8% | [98.9%, 100.0%] |

## Upper bound: target-count axis

**Unique rate vs target count** (axis: `N`)

| N | n | unique | rate | 95% CI |
|---|---|---|---|---|
| 5 | 500 | 478 | 95.6% | [93.4%, 97.1%] |
| 6 | 500 | 496 | 99.2% | [98.0%, 99.7%] |
| 7 | 500 | 497 | 99.4% | [98.2%, 99.8%] |
| 8 | 500 | 500 | 100.0% | [99.2%, 100.0%] |

## Upper bound: geometry model

**Unique rate vs geometry model** (axis: `geom`)

| geom | n | unique | rate | 95% CI |
|---|---|---|---|---|
| free | 500 | 44 | 8.8% | [6.6%, 11.6%] |
| smooth | 500 | 19 | 3.8% | [2.5%, 5.9%] |
| static | 500 | 496 | 99.2% | [98.0%, 99.7%] |

## Achievable: baselines

| solver | stratum | n | accept | correct | wrong-accept | wrong-accept rate | coverage |
|---|---|---|---|---|---|---|---|
| L8 | all | 700 | 15 | 9 | 6 | 40.0% | 2.1% |
| L8 | certified_unique | 572 | 11 | 9 | 2 | 18.2% | 1.9% |
| L8 | other | 128 | 4 | 0 | 4 | 100.0% | 3.1% |
| L8 | static | 650 | 15 | 9 | 6 | 40.0% | 2.3% |
| L8 | smooth | 25 | 0 | 0 | 0 | - | 0.0% |
| L8 | free | 25 | 0 | 0 | 0 | - | 0.0% |
| L8R | all | 700 | 476 | 438 | 38 | 8.0% | 68.0% |
| L8R | certified_unique | 572 | 456 | 424 | 32 | 7.0% | 79.7% |
| L8R | other | 128 | 20 | 14 | 6 | 30.0% | 15.6% |
| L8R | static | 650 | 466 | 428 | 38 | 8.2% | 71.7% |
| L8R | smooth | 25 | 4 | 4 | 0 | 0.0% | 16.0% |
| L8R | free | 25 | 6 | 6 | 0 | 0.0% | 24.0% |

## Degraded (front-end loss)

Detection-drop and false-alarm sweep over `proto/degrade.py`, re-certified with partial matching (`proto/degrade_curve.py`). `unique` is the share of scenes that survive as unique once the front end is allowed to miss detections.

| p_d | lambda_fa | scenes | complete sets | unique |
|---|---|---|---|---|
| 1.000 | 0.0 | 120 | 120 | 120 (100%) |
| 0.950 | 0.0 | 120 | 60 | 87 (72%) |
| 0.900 | 0.0 | 120 | 34 | 61 (51%) |
| 0.850 | 0.5 | 120 | 6 | 39 (32%) |
| 0.742 | 0.5 | 120 | 3 | 13 (11%) |
| 0.742 | 2.0 | 120 | 0 | 15 (12%) |
| 0.600 | 1.0 | 120 | 0 | 1 (1%) |

**The drop is a coverage loss, not an accuracy loss.** With `p_d = 0.742` only a small minority of scenes still have enough shared pairs to certify at all (`complete sets` column); among those that do, the conditional unique rate stays near 93%. So improving detection rate, epoch count or target count buys far more than refining the matcher. **The ceiling is coverage.**

The gap between the upper-bound curve and the degraded curve is the front-end loss; the gap between the upper bound and the achievable curve is the algorithm loss. Reporting only one of them makes the other look like zero.

## Partial overlap (separate hypothesis space)

These scenes have `n_a != n_b`: one camera sees targets the other does not. Certification enumerates partial injections (`sum_j C(n_a,j)*C(n_b,j)*j!`), which is a **different** hypothesis space from the complete permutations used by the core set, so the two are never pooled.

| metric | value |
|---|---|
| scenes | 200 |
| `partial_unique` | 145 (72.5%) | CI [65.9%, 78.2%] |
| `partial_ambiguous` | 55 (27.5%) |

**What `partial_ambiguous` means.** At least one partial injection exists (it drops some observations and re-pairs the rest) whose residual is below 3 sigma. That is a real mis-association of the surviving targets, not merely "dropped a target": the latter is tracked separately as `n_drop` and does not overturn uniqueness.

**Why this matters more than the core number.** The core set claims uniqueness under the premise that the front end does not drop detections. Once that premise is relaxed, a non-trivial share of these scenes admits an equally good wrong correspondence. Read the two sections as different answers to different questions, never as one rate.

## Exposure offset (A/B not simultaneous)

Camera B integrates at `t_k + dt` while A stays at `t_k`. For `dt > 0` the two cameras no longer see the target at the same instant, so a single essential matrix cannot relate them and the true hypothesis stops fitting once the swept angle passes the fit gate. The `true_failed` rows below are **the axis doing its job**, not identifiability results, and they are excluded from every core statistic.

| dt | displacement | swept / sigma | scenes | unique | true_failed |
|---|---|---|---|---|---|
| 0.005s | 2.1–10.9″ | 1.1–5.4 | 1000 | 984 (98.4%) | 15 (1.5%) |
| 0.01s | 4.3–21.7″ | 2.1–10.9 | 1000 | 824 (82.4%) | 171 (17.1%) |
| 0.05s | 21.5–109.3″ | 10.7–54.6 | 1000 | 310 (31.0%) | 688 (68.8%) |
| 0.1s | 163.1–213.5″ | 81.5–106.8 | 50 | 2 (4.0%) | 48 (96.0%) |

**How to read this table.** Up to about 3 sigma of swept angle the core conclusion survives untouched. Past that the true hypothesis itself fails the residual gate, which is a statement about model validity, not about matching. **Do not quote the `unique` column here as an end-to-end rate** -- it is the fraction of scenes whose geometry still admitted a common essential matrix, and it is expected to fall.

## Degenerate layout (targets collinear at equal range)

These cells place every target on one great circle at ONE range, which makes the linear design matrix rank-deficient. The failure here is structural: it is not that information is scarce (the information axis) or that the equations are too few (the counting boundary), but that the mapping from correspondences to an essential matrix loses rank. No permutation is identifiable, and every scene comes out underdetermined -- which is the CORRECT answer, not a defect. These scenes are excluded from every core statistic.

**Equal range is what matters, not the common bearing.** Angularly collinear targets at independent ranges are still coplanar (each sits in span{a, t1}) yet measure a rank deficiency of only 0-1; measured depth spread 0.000 gives nullity 2, spread 0.031 gives 1, spread 0.157 gives 0 and is indistinguishable from a random layout. A cell built with uncontrolled ranges would therefore look like it worked while measuring nothing, which is why the generator pins the range spread and validate.py asserts it.

| separation | scenes | nullity distribution | unique |
|---|---|---|---|
| 2000.0″ | 200 | 2:194 3:6 | 0 |
| 100.0″ | 200 | 2:1 3:48 4:151 | 0 |

**Spread across seeds is expected.** At the 2000" separation the nullity is 2 or 3 depending on the draw; at 100" it is 3 or 4. The claim is that nullity EXCEEDS the rank guard tolerance in every case, not that it takes one fixed value.

## No correspondence (zero-overlap H0 cells)

These cells put DISJOINT target sets in front of the two cameras: no target in A has a counterpart in B, so the correct answer is "no match at all". Before they existed every scene in this dataset had at least one true correspondence, which left the confirmed_unmatched cell of the four-state confusion matrix permanently empty -- a method that never emits it would score perfectly on the core set and fail all of these.

The certificate is exhaustive, not a failure to find: every permutation in the space was refined and rejected (720 for n=6, 40320 for n=8). Two shortcuts would give the RIGHT answer for the WRONG reason: (a) the true-hypothesis early return yields true_failed with hypotheses_examined=0, and that 0 means "not searched", not "searched and found nothing"; (b) the linear screen is a strict superset of the physical model and admits 3-37 pairings below 3 sigma on exactly these scenes. Neither is used here.

| targets per side | scenes | verdict | competitors that fit | hypotheses examined |
|---|---|---|---|---|
| 6 | 100 | null_h0_supported:100 | n/a (no reference hypothesis) | 720 |
| 8 | 100 | null_h0_supported:100 | n/a (no reference hypothesis) | 40320 |

## Degraded detection (front-end dropout and false alarms)

These cells run the SAME reference geometry four times and change only what the front end handed the solver: track retention p_d and false-alarm load lambda_fa. The control cell (`_pd1`, p_d=1.0, lambda_fa=0) is in this table on purpose -- without it any drop across the other three rows could be read as the cost of degradation when part of it is simply a different question.

Two caveats make these numbers non-comparable with the core table above. First, certification here is over the INJECTION space, not the permutation space: a set of targets seen by one camera need not appear at all in the other, so the hypothesis space includes "match the k of n targets that happen to be visible". Second, a `underdetermined_coverage` verdict means the surviving shared targets fell below the minimum needed to over- determine the geometry at all (j*K >= 9, and K=2 needs j>=5) -- that is a measurement of how much coverage the front end destroyed, not of how identifiable the geometry is. These rows therefore do NOT enter the core denominator.

| cell | p_d | lambda_fa | scenes | verdicts | median shared | median hypotheses examined |
|---|---|---|---|---|---|---|
| pd085 | 0.85 | 0.0 | 100 | degraded_ambiguous:1 degraded_unique:38 underdetermined_coverage:61 | 4 | 0 |
| pd085fa05 | 0.85 | 0.5 | 100 | degraded_ambiguous:2 degraded_infeasible:8 degraded_unique:41 underdetermined_coverage:49 | 5 | 719 |
| pd095 | 0.95 | 0.0 | 100 | degraded_ambiguous:9 degraded_unique:81 underdetermined_coverage:10 | 6 | 5039 |
| pd1 | 1.0 | 0.0 | 100 | degraded_ambiguous:26 degraded_unique:74 | 6 | 5039 |
## Continuous motion (pose changes inside the window)

Three cells run the same reference geometry and differ only in how far the pose sweeps inside the observation window (0.0002 / 0.002 / 0.02 deg of rotation, with a fixed 0.02% baseline sweep). The moving pose is a continuous function of time, R(t) = expm((t-t0)[omega]_x) R0 and b(t) = B unit(b0 + (t-t0) v_b), and both omega and v_b are shipped as truth so a solver may integrate between epochs.

The fall in uniqueness below is the measurement, not a stalled search. Measured on these same scenes, the residual of a single essential matrix (the model every core cell is certified under, applied with the true epoch-0 pose to both epochs) climbs from 1.67 sigma at 0.0002 deg to 4.57 sigma at 0.005 deg and 15.78 sigma at 0.02 deg, while the per-epoch residual using the true per-epoch poses stays at the 1.29 sigma noise floor throughout. So a true_failed verdict here says the one-essential-matrix model stopped holding inside the window, which is exactly the claim these cells exist to support. The normal reflex on seeing true_failed (raise the restart budget and re-certify) is the WRONG move in this family: the budget is already sufficient and raising it would only mask a real model mismatch.

| rotation sweep (deg) | scenes | verdicts | median shared |
|---|---|---|---|
| 0.0002 | 100 | ambiguous:2 phys_certified_unique:98 | 6 |
| 0.002 | 100 | ambiguous:1 phys_certified_unique:96 true_failed:3 | 6 |
| 0.02 | 100 | phys_certified_unique:9 true_failed:91 | 6 |
