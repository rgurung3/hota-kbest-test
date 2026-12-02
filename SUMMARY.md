# HOTA vs SORT matrices: what we did and what we found

## The goal

We want real-world cost matrices to test a k-best assignment method (Murty-style, compared against fastmurty). The idea was to take what HOTA solves on real tracking data, save those matrices, and use them as test inputs.

## What is in the repo

- `corpus/mot17_mpntrack.npz` and `.json`: 15,947 matrices that HOTA solves, one per frame, from the 21 MOT17 training sequences (7 videos, 3 detectors each), scoring MPNTrack's output.
- `corpus/mot17_sort.npz` and `.json`: 15,905 matrices that SORT builds while tracking, from the same 21 sequences. 9,391 of them went to SORT's solver (`solved = true`) and 6,514 did not.
- `dump_hota_matrices.py` and `dump_sort_matrices.py`: record the matrices by wrapping the solver call. TrackEval and SORT are not modified.
- `replay_kbest.py`: runs a k-best implementation on the matrices and compares it to a reference Murty built on scipy.
- `make_site_data.py` and the viewer site (https://rgurung3.github.io/Murty_Research/hota-viewers/): browse the boxes and matrices frame by frame.
- `hota_explainer.html`: a toy example showing how HOTA's per-frame matrix is built.

Sizes and shape of the data:

| | HOTA set | SORT set |
|---|---|---|
| Matrices | 15,947 | 15,905 (9,391 solved) |
| Larger side | median 16, max 52 | median 13, max 60 |
| Entries that are exactly 0 | about 92% | about 90% |
| Entry values | between -1 and 0 | between -1 and 0 |

Lots of exact ties, so compare k-best results by cost and not by the exact assignment.

## What we found about HOTA

**HOTA is an evaluation metric, not a tracker.** It takes a tracker's finished output and the ground truth and scores how well they agree. It never predicts anything.

**The matrices are per frame, but they depend on the whole video.** HOTA runs in two passes (the first part is in the paper, the second in TrackEval's code):

1. **Pass 1, once per video.** It builds one table over all GT IDs and tracker IDs by adding up IoU over every frame. For example the table is 62 × 47 for MOT17-02-DPM, and 133 × 96 at the largest.
2. **Pass 2, once per frame.** For each frame it cuts out the rows and columns for the IDs present, multiplies by that frame's IoU, and solves with `linear_sum_assignment`. This is the matrix we recorded.

So each frame's matrix mixes in information from other frames, including future ones. That's why it's not a live-tracking matrix, and why it has nothing to do with prediction.

### What the paper says (Luiten et al., IJCV 2021, arXiv 2009.07736)

- **Per frame (p. 6-7):** "The matching between gtDets and prDets is bijective (one-to-one) in each frame." Bijective matching with the Hungarian algorithm is also described on p. 4.
- **Matching score (p. 8, Eq. 15):** The Hungarian algorithm maximises in priority order the number of true positives, then the mean association score A, then the mean localisation similarity S. The score for each pair is `MS(i,j) = 1/ε + A_max(i,j) + ε·S(i,j)` if `S(i,j) ≥ α`. A_max is a proxy for A, because A depends on which matches are chosen and so can't be optimised directly.
- **Per alpha (p. 8):** "For each α value the matching between gtDets and prDets is performed separately."
- **Needs the whole video (p. 12 and p. 13):** association "is measured over the entire video, and the association score for each TP depends on how well it is associated in the future". The paper proposes an online variant, OHOTA.

### Paper vs TrackEval (the code behind our corpus)

I haven't read TrackEval's source here. This comes from the formula in `dump_hota_matrices.py`'s docstring.

| | Paper (Eq. 15) | TrackEval (our corpus) |
|---|---|---|
| Entry | `1/ε + A_max + ε·S` | `global_alignment_score × IoU` |
| How terms combine | additive, strict priority | multiplicative |
| Threshold S ≥ α | inside the matching | applied after the solve |
| Solved | once per alpha | once per frame |

So our corpus is what TrackEval really solves, not a copy of the paper's matrices.

## What we found about SORT

SORT (Bewley et al., ICIP 2016) is an online tracker. In each frame it uses a Kalman filter to predict where each existing track should be, then builds a matrix of -IoU between the new detections (rows) and those predicted tracks (columns), and assigns detections to tracks. It uses only the current and earlier frames and no ground truth. It only calls its solver when a detection overlaps more than one track, or the reverse.

## HOTA vs SORT

| | HOTA per-frame matrix | SORT matrix |
|---|---|---|
| Job | scoring a tracker | tracking |
| Rows | GT boxes | new detections |
| Columns | tracker output boxes | existing tracks, predicted forward |
| Uses ground truth | yes | no |
| Uses future frames | yes, via the global table | no |
| Entry | global score × IoU | -IoU |
| Prediction | none | Kalman predicted positions |

Both are solved with a Hungarian-style linear assignment. The difference is what is on each side of the matrix.

## What this means for the project

- The HOTA matrices are valid test inputs, with real sizes, ties and sparsity. But they are not what a live tracker would give a k-best method.
- The SORT matrices are closer to live tracking. Use `--solved-only` to keep the 9,391 where a real choice was made.
- Both only use IoU, so they have no smooth likelihood costs, no gating, and no "leave unmatched at a cost" option. Real k-best trackers (multi-hypothesis, JPDA, random-finite-set filters) use those.

## Options to go further

1. Re-record SORT with a Mahalanobis (likelihood) cost and a gate on distant pairs, using SORT's own Kalman predictions.
2. Add miss and false-alarm options so the matrices allow partial assignment, like fastmurty.
3. Use crowded data such as MOT20 for bigger matrices.
4. Record matrices from a real multi-hypothesis or random-finite-set tracker.
5. Add the paper's per-alpha Eq. 15 matrices, which have forbidden entries wherever S < α.
6. Add the HOTA global tables as bigger test cases (up to 133 × 96), though HOTA never solves them.

## Open questions

- What does the "ordergraph" method exploit (ties, sparsity, value spread, size)? That decides which of the options above matter.
- Do we need partial-assignment semantics, as fastmurty uses?

## References

- Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking", IJCV 2021 (arXiv 2009.07736).
- Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016 (arXiv 1602.00763).
- Milan et al., "MOT16: A Benchmark for Multi-Object Tracking" (arXiv 1603.00831), and Dendorfer et al., "MOTChallenge" (arXiv 2010.07548).
- Brasó and Leal-Taixé, "Learning a Neural Solver for Multiple Object Tracking", CVPR 2020 (arXiv 1912.07515).
- Murty, "An Algorithm for Ranking All the Assignments in Order of Increasing Cost", Operations Research, 1968. Miller, Stone and Cox, "Optimizing Murty's Ranked Assignment Method", 1997.

Titles and arXiv numbers other than HOTA's were written from memory and should be double-checked before citing.
