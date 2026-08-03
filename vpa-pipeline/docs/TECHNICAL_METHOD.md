# Spatially Grounded Visual Progress Analysis from Passive 360° Site Walks

**A geometry-first formulation of cross-visit registration, confidence-gated correspondence, and evidence-linked change explanation**

---

## Abstract

Construction sites evolve continuously, yet progress is still largely assessed by walking the site and comparing what memory or opportunistic photography happens to capture. We formulate *visual progress analysis* (VPA) as the problem of recovering a spatially grounded account of change between two temporally separated, passive 360° walks of the same place—without BIM, surveyed control points, or per-site model training.

Each visit yields an independent monocular reconstruction in an arbitrary coordinate frame. Reconstruction itself is tractable; the difficulty lies in the closed loop of (i) recovering a shared sense of place across visits, (ii) deciding which views are actually comparable under differing pacing, path shape, and viewpoint, and (iii) explaining change without inventing structure that is not supported by the evidence. Appearance-only matching and frame-index alignment both fail under these conditions, and equirectangular parallax is easily misread as structural change.

We present a geometry-first, inference-time pipeline. Independent maps are built per visit; the earlier walk is localized into the later reference map; a global similarity transform recovers a shared coordinate system. Correspondence then fuses place-level visual similarity with pose consistency under a banded search, producing confidence-gated matches rather than accepting either signal alone. Matched stations are represented as midpoints in the shared frame, enabling open-world monitoring that remains requeryable and traceable to inspectable before-and-after views.

---

## 1. Introduction and Problem Setting

### 1.1 Motivation

Let a construction site be observed at two times \(t_1 < t_2\) by passive 360° video walks

\[
\mathcal{V}_1 = \{I^{(1)}_k\}_{k=1}^{N_1},\qquad
\mathcal{V}_2 = \{I^{(2)}_\ell\}_{\ell=1}^{N_2},
\]

captured without intentional revisit planning, surveyed control, or a site-specific trained model. The operational goal is not merely to detect “something changed,” but to produce a *spatially grounded* account: which locations along the walk changed, in what way, with evidence that can be inspected and re-queried.

Appearance alone is fragile on real sites (illumination, weather, people, material clutter). Geometry without language is hard to operationalize for stakeholders. Language without geometric grounding tends to invent or drift. The intended system therefore couples the three: geometry recovers place; language interfaces to it; evidence keeps explanations honest.

### 1.2 Formal problem

Denote monocular SLAM reconstructions of the two walks as maps

\[
\mathcal{M}_1 = (\mathcal{P}_1, \mathcal{T}_1),\qquad
\mathcal{M}_2 = (\mathcal{P}_2, \mathcal{T}_2),
\]

where \(\mathcal{P}_r\) is a point cloud and \(\mathcal{T}_r = \{\mathbf{T}^{(r)}_k\}\) is a trajectory of camera poses in \(\mathrm{SE}(3)\) (or \(\mathrm{SE}(3)\) up to scale for pure monocular SLAM), each expressed in its own arbitrary frame \(\mathcal{F}_r\).

We seek:

1. **Shared frame.** A similarity transform \(T\in\mathrm{Sim}(3)\) that maps \(\mathcal{F}_1\) into \(\mathcal{F}_2\) (or an equivalent shared frame), so that camera centres and map points become co-located where the scene is static.
2. **Comparable views.** A correspondence set

   \[
   \mathcal{C} = \{(i_m, j_m, c_m)\}_{m=1}^{M},
   \]

   pairing frames from visit 1 and visit 2 with confidence \(c_m\), such that each pair observes approximately the same place under different times.
3. **Evidence-linked change.** For selected stations, structured semantic descriptions of persistent construction change, with spatial localization along the walk and visual grounding (regions of interest on the matched images).

### 1.3 Why naive baselines fail

- **Frame-index alignment.** Walks differ in pacing and path length; index \(k\) at \(t_1\) is not index \(k\) at \(t_2\).
- **Appearance-only matching.** Visual place recognition (VPR) can confuse visually similar but spatially distant corridors, and can prefer viewpoint-similar frames that are not pose-consistent after registration.
- **Unregistered comparison.** Without a shared frame, “nearby” is undefined; parallax between slightly offset 360° viewpoints can dominate photometric difference and be misread as structural change.

Hence the method is *geometry-first*: registration and pose-consistent gating precede semantic change explanation.

---

## 2. Independent Reconstruction per Visit

### 2.1 Observation model

Each walk is treated as a monocular equirectangular video sequence. Frames are temporally subsampled (e.g. from 30 Hz capture to a sparse tracking rate) to yield keyframes suitable for feature-based SLAM. Lens geometry is modelled as a spherical (equirectangular) camera with known image resolution \((W,H)\).

### 2.2 Feature-based visual SLAM

For each visit \(r\in\{1,2\}\), a feature-based visual SLAM system estimates:

- keyframe poses \(\mathbf{T}^{(r)}_k = (\mathbf{R}^{(r)}_k, \mathbf{t}^{(r)}_k)\),
- a sparse (and optionally densified) map \(\mathcal{P}_r\),
- tracked landmarks supporting localization quality.

The absolute scale of monocular SLAM is typically unobservable; only relative scale within a single map is consistent. Cross-visit comparison therefore requires recovering *relative* scale between maps as part of \(\mathrm{Sim}(3)\).

### 2.3 Arbitrary frames and viewer convention

Native SLAM coordinates need not coincide with a human-interpretable “up” axis. For visualization and pairwise geometry we adopt a fixed linear change of basis

\[
A_{\mathrm{viewer}} = \mathrm{diag}(1,-1,-1,1),
\]

mapping homogeneous points by \(\mathbf{p}_{\mathrm{viewer}} = (A_{\mathrm{viewer}}[\mathbf{p};1])_{1:3}\). All subsequent pose distances and station midpoints are expressed in this shared viewer convention after registration.

**Contribution (reconstruction stage).** Two independent, temporally separated 360° walks are lifted into metric-up-to-scale maps without BIM or surveyed control—providing the geometric substrate for registration and correspondence.

---

## 3. Cross-Visit Registration via Localization and Sim(3)

### 3.1 Reference frame choice

Without loss of generality, visit 2 is taken as the *reference* map \(\mathcal{M}_2\). Visit 1 must be expressed in \(\mathcal{F}_2\). This matches the operational intuition that the later survey is the current site state against which earlier evidence is warped.

### 3.2 Relocalization of visit-1 observations in the visit-2 map

Images (or keyframes) from visit 1 are localized into \(\mathcal{M}_2\) with mapping disabled, producing for a subset of frames \(f\) a *localized* camera centre \(\mathbf{x}_f^{(\ell)}\) in \(\mathcal{F}_2\), together with the original centre \(\mathbf{x}_f^{(s)}\) in \(\mathcal{F}_1\).

Successful relocalization yields putative 3D correspondences

\[
\{(\mathbf{x}_f^{(s)}, \mathbf{x}_f^{(\ell)})\}_{f\in\mathcal{F}_{\mathrm{loc}}}.
\]

### 3.3 Residual gating of localization pairs

A provisional Umeyama estimate \((\hat{s},\hat{R},\hat{\mathbf{t}})\) on all localization pairs defines residuals

\[
r_f = \bigl\|\hat{s}\,\hat{R}\,\mathbf{x}_f^{(s)} + \hat{\mathbf{t}} - \mathbf{x}_f^{(\ell)}\bigr\|.
\]

Frames with \(r_f > r_{\max}\) (typical \(r_{\max}=0.5\) in map units) are discarded. Optional filters include a minimum tracked-landmark count and top-\(k\) selection by residual. This rejects poorly localized outliers before the final transform fit.

### 3.4 Umeyama similarity estimation

Given cleaned point sets \(\mathrm{src}=\{\mathbf{x}_i\}\), \(\mathrm{dst}=\{\mathbf{y}_i\}\) of size \(n\ge 3\), Umeyama’s method estimates \(s>0\), \(R\in\mathrm{SO}(3)\), \(\mathbf{t}\in\mathbb{R}^3\) minimizing

\[
\sum_{i=1}^{n}\bigl\|s R\mathbf{x}_i + \mathbf{t} - \mathbf{y}_i\bigr\|^2.
\]

With centroids \(\boldsymbol{\mu}_s,\boldsymbol{\mu}_d\) and centred matrices \(X_c,Y_c\),

\[
C = \frac{1}{n} Y_c^\top X_c = U\,D\,V^\top,
\]

\[
S = I,\quad
\text{if }\det(U)\det(V)<0\text{ then }S_{33}=-1,
\]

\[
R = U S V^\top,\qquad
s = \frac{\mathrm{tr}(D S)}{\sigma_s^2},\qquad
\mathbf{t} = \boldsymbol{\mu}_d - s R\boldsymbol{\mu}_s,
\]

where \(\sigma_s^2\) is the average squared norm of centred source points. The homogeneous transform is

\[
T =
\begin{bmatrix}
sR & \mathbf{t}\\
\mathbf{0}^\top & 1
\end{bmatrix}
\in\mathrm{Sim}(3).
\]

### 3.5 Robust fitting via RANSAC

To further resist residual outliers, RANSAC samples minimal subsets of size 3, estimates Umeyama, and counts inliers under

\[
\|s R\mathbf{x}+\mathbf{t}-\mathbf{y}\| < \tau_{\mathrm{RANSAC}}
\]

(typical \(\tau_{\mathrm{RANSAC}}=1.0\) map units). The best inlier set is refit; RMSE on inliers reports alignment quality.

### 3.6 Warping the earlier map

Camera centres and map points of visit 1 are mapped into the reference frame:

\[
\mathbf{p}' = s R\mathbf{p} + \mathbf{t}.
\]

After this step, both trajectories \(\{\mathbf{p}^{(1')}_i\}\) and \(\{\mathbf{p}^{(2)}_j\}\) live in a common coordinate system suitable for pose-consistent matching.

**Contribution (registration).** Cross-visit place recovery is cast as *localize-then-Sim(3)*: appearance-driven localization provides 3D correspondences; Umeyama+RANSAC recovers scale, rotation, and translation without surveyed control. The later visit defines the shared spatial frame.

---

## 4. Spatially Consistent Correspondence

Having a shared frame is necessary but not sufficient: one must still decide *which frames* from the two walks observe the same place.

### 4.1 Overlap mask from localization quality

Only visit-1 frames that participated in successful localization (under residual \(r_f\le r_{\max}\)) are eligible for matching. This defines a boolean overlap mask over the frame grid, preventing correspondence in regions where geometry never co-registered.

### 4.2 Visual place embeddings

Each eligible frame is mapped to a unit embedding via a frozen vision transformer place encoder (DINOv2-family CLS features), after equirectangular resize and ImageNet normalization:

\[
\mathbf{e}^{(r)}_k = \frac{\phi(I^{(r)}_k)}{\|\phi(I^{(r)}_k)\|_2}\in\mathbb{R}^{d}.
\]

The cosine similarity matrix is

\[
S_{ij} = \mathbf{e}^{(1)}_i \cdot \mathbf{e}^{(2)}_j \in [-1,1].
\]

High \(S_{ij}\) indicates appearance place similarity, not necessarily pose agreement.

### 4.3 Local trajectory scale and pose tolerance

Let consecutive camera centres along each trajectory define median step length

\[
\Delta = \mathrm{median}\bigl\{\|\mathbf{p}_{k+1}-\mathbf{p}_k\|\bigr\}
\]

over both walks. A pose tolerance is

\[
\tau = \alpha\,\Delta
\]

with \(\alpha\) a dimensionless multiplier (typical \(\alpha=15\)), so that “nearby in pose” is expressed in units of local walk resolution rather than absolute meters (unavailable under monocular scale ambiguity).

### 4.4 Soft pose consistency factor

For a candidate pair \((i,j)\) with distance

\[
d_{ij} = \|\mathbf{p}^{(1')}_i - \mathbf{p}^{(2)}_j\|,
\]

define

\[
\rho_{ij} = \frac{d_{ij}}{\tau},\qquad
f_{\mathrm{pose}}(d_{ij}) = \frac{1}{1+\rho_{ij}^2}\in(0,1].
\]

Thus \(f_{\mathrm{pose}}\to 1\) when centres nearly coincide and decays as a Cauchy-like soft gate when poses disagree.

### 4.5 Hybrid scoring (fusion of place and pose)

A fused score combines visual similarity with pose agreement:

\[
\sigma_{ij} = S_{ij}\, f_{\mathrm{pose}}(d_{ij}).
\]

Equivalently, one may construct a hybrid *cost* for path algorithms,

\[
C_{ij} =
w_{\mathrm{pose}}\,\mathrm{clip}\!\Bigl(\frac{d_{ij}}{d_{\max}},0,1\Bigr)
+ w_{\mathrm{vpr}}\,(1-S_{ij}),
\]

with \(w_{\mathrm{pose}}+w_{\mathrm{vpr}}=1\) (typical \(w_{\mathrm{pose}}=0.35\), \(w_{\mathrm{vpr}}=0.65\)) and \(d_{\max}\) proportional to path length (e.g. \(15\%\) of the longer trajectory length). High \(\sigma\) / low \(C\) means a good match.

### 4.6 Banded search (Sakoe–Chiba-style locality)

Even with fused scores, unconstrained \(\arg\max_j S_{ij}\) can leap across the site. A band of relative width \(\beta\) (typical \(\beta=0.25\)) restricts \(j\) near the proportional index

\[
j_{\mathrm{center}}(i) = i\cdot\frac{N_2-1}{N_1-1},
\]

\[
j\in\bigl[j_{\mathrm{center}}(i)-B,\, j_{\mathrm{center}}(i)+B\bigr],\quad
B=\lceil\beta\max(N_1,N_2)\rceil.
\]

This encodes the soft prior that walks cover similar spatial extents in similar order, without forcing exact temporal synchrony.

### 4.7 Independent (no-DTW) matching as production correspondence

Dynamic time warping (DTW) on \(C\) yields a globally monotone path and is useful as a baseline. On real sites, however, walks may reverse, pause, or revisit corridors; enforcing full monotonicity can *force* incorrect matches.

The production correspondence therefore uses *independent* per-frame maximization inside the band:

\[
j^*(i) = \arg\max_{j\in\mathrm{band}(i)} \sigma_{ij},
\]

followed by a local geometric refine of width \(B_{\mathrm{ref}}\) (typical \(15\) frames):

\[
j_{\mathrm{ref}}(i) = \arg\max_{j\in[j^*(i)\pm B_{\mathrm{ref}}]} \sigma_{ij}.
\]

Run-2 indices may repeat or locally reverse—reflecting real revisit structure rather than inventing a forced alignment path.

### 4.8 Confidence gating

For a refined pair \((i,j)\), define neighbourhood consistency along the matched chain:

\[
\mathrm{neigh}_{ij} =
\begin{cases}
\dfrac{1}{1+\bigl|S_{ij}-\tfrac{1}{2}(S_{i_-,j_-}+S_{i_+,j_+})\bigr|}
& \text{interior},\\[6pt]
1 & \text{endpoints},
\end{cases}
\]

where \((i_\pm,j_\pm)\) are adjacent matched indices. The combined confidence is

\[
c_{ij} = S_{ij}\cdot \mathrm{neigh}_{ij}\cdot f_{\mathrm{pose}}(d_{ij}).
\]

A pair is retained iff

\[
c_{ij} \ge c_{\min}
\]

(typical \(c_{\min}=0.35\)). Matches failing the gate are treated as *coverage gaps*, not as evidence of change.

**Contribution (correspondence).** Place recognition and pose consistency are fused under a banded independent matcher, with an explicit multiplicative confidence that must clear a gate. Neither VPR nor pose alone decides correspondence.

---

## 5. Station Representation and Walk Parameterization

### 5.1 Matched station as spatial midpoint

For a confident pair with centres \(\mathbf{p}_1=\mathbf{p}^{(1')}_i\) and \(\mathbf{p}_2=\mathbf{p}^{(2)}_j\),

\[
\mathbf{p}_{\mathrm{station}} = \tfrac{1}{2}\bigl(\mathbf{p}_1+\mathbf{p}_2\bigr).
\]

The midpoint is a robust *proxy for the place both cameras observed*, even when the two poses do not perfectly coincide after \(\mathrm{Sim}(3)\). It sits on the aligned point cloud and provides a single pickable station for inspection.

### 5.2 Walk fraction and path distance

Order stations by visit-1 index. Let \(i_{\min},i_{\max}\) be the range of confident indices. The normalized walk coordinate is

\[
w_i = \frac{i-i_{\min}}{i_{\max}-i_{\min}}\in[0,1].
\]

Arc length along the aligned visit-1 trajectory up to \(i\) yields a path distance \(s_i\) in map units. Together \((\mathbf{p}_{\mathrm{station}}, w_i, s_i, c_{ij})\) form a *station record*: spatially localized, ordered along the walk, and confidence-tagged.

**Contribution (stations).** Correspondence is materialized as a discrete set of 3D stations in the shared frame—the geometric atoms of subsequent sampling, visualization, and querying.

---

## 6. Photometric Change Candidates (Geometry-Constrained)

On confident pairs only, structural similarity (SSIM) between the matched equirectangular images provides a cheap photometric cue:

\[
\mathrm{SSIM}(I^{(1)}_i, I^{(2)}_j) < \theta_{\mathrm{SSIM}}
\]

(typical \(\theta_{\mathrm{SSIM}}=0.80\)) flags a *change candidate*. Importantly, SSIM is never applied to unregistered or low-confidence pairs: photometric difference without pose agreement is dominated by parallax and viewpoint, not construction progress.

This stage is complementary to later multimodal analysis: SSIM proposes; language and region evidence explain—but only where geometry already says the views are comparable.

---

## 7. Evidence-Linked Multimodal Change Analysis

### 7.1 Why language needs geometric grounding

Given a matched pair \((I^{(1)}, I^{(2)})\) known to observe approximately the same place, a multimodal vision–language model can be prompted to describe *persistent construction change*, while being instructed to suppress:

- parallax / viewpoint offset,
- transient people and vehicles (unless operationally relevant),
- pure illumination or weather shifts.

Structured outputs include severity, categories, textual summary, and image-space bounding boxes on one or both scans.

### 7.2 Region grounding and optional mask refinement

Detected regions \(b_k = (y_1,x_1,y_2,x_2)\) in normalized image coordinates localize claimed changes on the equirectangular frame. Box-prompted segmentation may refine each box into a pixel mask \(M_k\), yielding inspectable overlays. The theoretical role of masks is not “more AI,” but *tighter evidence*: claims remain attached to image support that a human can verify.

### 7.3 Site-level sampling and synthesis

Let \(\mathcal{C}^+\) be the confident station set sorted by walk order. Even sampling of \(N\) stations (typical \(N=6\)) selects indices

\[
i_k = \mathrm{round}\!\Bigl(k\cdot\frac{|\mathcal{C}^+|-1}{N-1}\Bigr),\quad k=0,\ldots,N-1,
\]

covering start, end, and intermediate places without clustering only in one corridor. Per-station analyses are then aggregated into a site-level narrative. The sampling is *spatial* (walk-ordered), not random over appearance.

### 7.4 Requeryability without rematching

Because stations, confidences, and image paths persist in the shared frame, subsequent natural-language queries can bind to an existing station (or re-run analysis on demand) without rebuilding the map or re-solving correspondence. This closes the *inspect → ask → refine* loop over fixed geometry.

**Contribution (semantics).** Change language is conditioned on geometrically validated pairs and remains evidence-linked (boxes/masks and before–after views). Site reports are synthesized from spatially stratified stations, not from unconstrained video captioning.

---

## 8. End-to-End Method Summary

The full inference-time loop is:

\[
\begin{aligned}
(\mathcal{V}_1,\mathcal{V}_2)
&\xrightarrow{\mathrm{SLAM}}
(\mathcal{M}_1,\mathcal{M}_2)\\
&\xrightarrow{\mathrm{localize}+\,\mathrm{Umeyama/RANSAC}}
T\in\mathrm{Sim}(3)\\
&\xrightarrow{\mathrm{VPR}\,\times\,f_{\mathrm{pose}}\,\mathrm{(banded)}}
\mathcal{C}\\
&\xrightarrow{c\ge c_{\min}}
\mathcal{C}^+,\ \{\mathbf{p}_{\mathrm{station}}\}\\
&\xrightarrow{\mathrm{sample}+\,\mathrm{VLM}+\,\mathrm{regions}}
\text{evidence-linked progress account.}
\end{aligned}
\]

Design principles:

1. **Geometry before language.** Shared place and comparable views are established first.
2. **Fusion over single cues.** VPR and pose must agree; confidence is multiplicative.
3. **Independent matching over forced DTW** when real walks violate monotonicity.
4. **Open-world, no per-site training.** Frozen place encoder + general VLM; no BIM / control / fine-tuning required.
5. **Traceability.** Every claim attaches to a station, confidence, and inspectable image pair.

---

## 9. Discussion

### 9.1 Relation to classical registration and place recognition

Classical ICP assumes dense overlapping clouds and a good initialization; here initialization and scale come from SLAM localization + Umeyama. Classical VPR retrieves places by appearance; here retrieval is *constrained and gated* by registered pose. The method sits at their intersection: SLAM provides the metric scaffold; deep place features provide the appearance prior; soft pose factors prevent geometric contradictions.

### 9.2 Parallax and false change

Equirectangular capture amplifies baseline-dependent parallax. By requiring \(f_{\mathrm{pose}}\) and \(c_{ij}\) thresholds before photometric or semantic change analysis, the pipeline reduces the most common failure mode: treating viewpoint shift as construction progress.

### 9.3 Limitations (theoretical)

- Monocular scale is recovered only *relatively* via \(\mathrm{Sim}(3)\); absolute metric lengths remain map units unless an external scale prior is introduced.
- Banded matching assumes roughly similar walk coverage; pathological path divergence may leave large unmatched regions (correctly reported as gaps, not as change).
- Semantic severity and categories inherit the biases and failure modes of the multimodal model; geometric gating bounds *where* they may speak, not *whether* every box is perfect.
- Dynamic objects and drastic appearance change (e.g. fully rebuilt facades) can degrade both localization and VPR; residual gating and confidence floors are partial mitigations.

### 9.4 Why this framing

Appearance alone is fragile. Geometry alone is hard to use for progress storytelling. Language alone drifts. The contribution is the closed loop that recovers shared place, confidence-gates comparable views, and explains change only where evidence sits on the walk—turning two passive 360° surveys into a spatially grounded, requeryable account of what actually changed between visits.

---

## Appendix A. Notation

| Symbol | Meaning |
|--------|---------|
| \(\mathcal{V}_r, I^{(r)}_k\) | Walk \(r\), frame \(k\) |
| \(\mathcal{M}_r,\mathcal{P}_r,\mathcal{T}_r\) | Map, cloud, trajectory of visit \(r\) |
| \(\mathcal{F}_r\) | Coordinate frame of visit \(r\) |
| \(T=(s,R,\mathbf{t})\in\mathrm{Sim}(3)\) | Similarity mapping visit 1 → reference |
| \(\mathbf{e}^{(r)}_k, S_{ij}\) | Place embedding; cosine similarity |
| \(\Delta,\tau\) | Median step; pose tolerance |
| \(f_{\mathrm{pose}}, \sigma_{ij}, c_{ij}\) | Pose factor; fused score; confidence |
| \(\mathbf{p}_{\mathrm{station}}, w_i\) | Station midpoint; walk fraction |

## Appendix B. Default geometric hyperparameters (typical operating point)

| Quantity | Typical value | Role |
|----------|---------------|------|
| Localization residual gate \(r_{\max}\) | \(0.5\) map units | Overlap / Sim(3) inliers |
| RANSAC inlier threshold | \(1.0\) map units | Robust Sim(3) |
| Pose step multiplier \(\alpha\) | \(15\) | \(\tau=\alpha\Delta\) |
| Band fraction \(\beta\) | \(0.25\) | Local search |
| \(w_{\mathrm{pose}}, w_{\mathrm{vpr}}\) | \(0.35,\ 0.65\) | Hybrid cost |
| Confidence floor \(c_{\min}\) | \(0.35\) | Gate matches |
| SSIM change threshold | \(0.80\) | Photometric candidates |
| Site sample size \(N\) | \(6\) | Even walk coverage |

## Appendix C. Conceptual contributions (checklist)

1. **Inference-time VPA formulation** for passive 360° walks without BIM, surveyed control, or per-site training.
2. **Localize-then-Sim(3)** cross-visit registration with residual gating and RANSAC-Umeyama.
3. **Banded VPR × soft-pose fusion** with independent (non-DTW) matching adapted to non-monotone walks.
4. **Multiplicative confidence** \(c = S\cdot\mathrm{neigh}\cdot f_{\mathrm{pose}}\) as an explicit acceptance criterion.
5. **Station midpoints** as the spatial atoms of inspection and querying in the shared frame.
6. **Geometry-constrained photometric and multimodal change analysis**, with spatially even site sampling and evidence-linked region grounding.
7. **Requeryable spatial evidence store**: correspondence solved once; language interfaces repeatedly without rematching.
