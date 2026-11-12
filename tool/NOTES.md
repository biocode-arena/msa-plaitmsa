# PlaitMSA 0.1.0

A consistency-based protein multiple sequence aligner written from scratch in
C++17 (single source file, `src/main.cpp`, standard library + pthreads only).
CPU only; nothing runs on a GPU.

```
align/build.sh                      # g++ -O3, writes bin/plaitmsa (+ bin/plaitmsa_avx2)
align/run.sh in.fasta out.afa 8     # aligned FASTA, input order, original residues
```

`run.sh` uses the AVX2+FMA binary only when `/proc/cpuinfo` lists both flags,
otherwise the portable x86-64 binary. If `bin/` is missing it calls `build.sh`.

## Algorithm

1. **Pairwise posteriors (all pairs, threaded).** For every sequence pair a
   pair-HMM forward/backward pass gives the posterior probability that
   residue `x_i` is aligned to `y_j`.
   - States: match M and two pairs of insert states (short gaps and long
     gaps), i.e. a double-affine gap model. No direct insert-X to insert-Y
     transition.
   - Emissions are odds ratios `2^(s/2)` from BLOSUM62 half-bit scores
     (insert emissions cancel, so they are 1); unknown residues score -0.5.
   - Transition values: gap open 0.01195 / 0.00801, gap extend 0.3966 /
     0.8989, start distribution M 0.6815, short insert 8.6e-5, long insert
     0.1592 (the published ProbCons defaults).
   - Termination is made symmetric with the start: a trailing gap costs the
     same as a leading gap (`end_I = init_I * (1-ext) / open`). With the
     textbook termination a trailing gap was about 12x more expensive than a
     leading one, which made the last residue of a short sequence stick to
     the last residue of a long C-terminal extension.
   - Implementation: probability space in double precision, rescaled every
     16 rows; only the forward M matrix is stored, the backward pass is
     combined with it row by row. The gap-state recurrence is unrolled by 4.
   - The matrix is thresholded at 0.005 and stored sparse, in both
     orientations.
2. **Distances and guide tree.** `d(x,y) = 1 - sum(P^2)/sum(P)` over the
   posterior matrix (the posterior-weighted mean posterior). Unlike expected
   accuracy divided by the shorter length, this does not push sequences with
   long unalignable extensions to the root of the tree. UPGMA on `d`.
   The same pass gives the family's mean similarity `s` (mean of `1-d`).
   **Posterior flattening for small divergent families:** every stored
   posterior is replaced by `P^gamma` with
   `gamma = 1 - 0.4 * clamp((20-N)/8) * clamp((0.75-s)/0.15)`, so gamma is
   0.6 for N <= 12 with s <= 0.6 and 1 (no change) for N >= 20 or s >= 0.75.
   With few sequences the consistency step has few intermediates to
   accumulate weak evidence from, and giving weak posteriors more weight
   compensates (measured below). Distances and the tree use the unflattened
   values.
3. **Sequence weights.** ClustalW-style weights from the tree (each branch
   length shared among the leaves below it), normalised to mean 1.
4. **Consistency transformation, 2 rounds, threaded.**
   `P'_xy = ((w_x+w_y) P_xy + sum_z w_z P_xz P_zy) / sum(w)`, sparse-sparse
   products into a dense per-pair accumulator, thresholded at 0.005 again.
   Only entries >= 0.015 enter the products (both factors); the direct term
   and the output keep everything >= 0.005. Before the product threshold
   this step was 95% of the run time on a 122-sequence family (perf); the
   threshold cut that run from 16.8 s to 5.3 s. TC moved by less than 0.1
   point on each of the five sets when the threshold went from none to 0.01,
   and again from 0.01 to 0.015.
5. **Progressive alignment** along the guide tree. Each join is a
   profile-profile dynamic programme on
   `S[a][b] = sum_{x in A, y in B} w_x w_y P'_xy(i,j)` for the residues in
   columns `a`, `b`. Three states (match, gap in A, gap in B) with a small
   affine gap-open penalty, scaled by column occupancy and by the family's
   typical posterior magnitude (mean row maximum of `P'`; open = 0.2 x that
   scale, extension 0). Terminal gaps are free and matching two columns with
   no posterior support costs nothing, so weakly supported residues stay
   contiguous with their anchored neighbours instead of being scattered.
6. **Iterative refinement** (tree-edge and random bipartition realignment)
   is implemented but **off by default**: on every set I tried it lowered TC
   or left it unchanged (see below).

Complexity: O(N^2 L^2) for the posteriors, O(N^3 L r^2) for consistency with
`r` nonzeros per sparse row. Memory is dominated by the N^2 sparse matrices.

## What I measured

Development data: the 8 supplied `dev/mini` families (true references), and
a sanity set I built from 90 Pfam seed alignments fetched from the InterPro
API (`PF00001`-`PF00259`, 6-150 sequences; core = columns with <=10% gaps).
Pfam seeds are curated alignments, not structural truth, and are not the
benchmark references; I used them only to see the direction of changes on
more and larger families. From the 43 smallest I also made two stress sets
by adding random terminal extensions (40-400 residues, 40% of sequences per
end) or random internal insertions (30-200 residues in 30% of sequences, plus a
20-150 residue N-terminal extension in 15%), lower-cased so they are
unscored.

TC / SP, 8 threads:

| configuration | mini (8) | Pfam-small (43) | + terminal ext. | + insertions |
|---|---|---|---|---|
| first version (expected-accuracy tree, plain MEA DP, 100 refinement iterations) | 0.482 / 0.716 | 0.683 / 0.888 | 0.602 / 0.857 | 0.611 / 0.871 |
| same, refinement off | 0.493 / 0.719 | 0.688 / 0.888 | 0.620 / 0.857 | 0.641 / 0.874 |
| final pipeline with posterior flattening switched off | 0.492 / 0.717 | 0.692 / 0.889 | 0.638 / 0.869 | 0.638 / 0.878 |
| submitted defaults (flattening on) | 0.537 / 0.755 | 0.692 / 0.889 | 0.638 / 0.869 | 0.641 / 0.879 |

Full 90-family Pfam set with the submitted defaults: TC 0.604, SP 0.886,
39 s wall in total at 8 threads (first version: TC 0.588, SP 0.885). On the
47 families with more than 45 sequences: TC 0.523, SP 0.883.

The flattening rule was derived on these same families, so its mini-set
gain (+4.5 TC, +3.8 SP) is an in-sample number. Per family, TC rises in
five (BB11003 +5.7, BB11005 +6.8, BB11006 +8.3, BB11007 +7.0, BB11008 +10.2
points), falls in one (BB11004 -2.2) and is unchanged in two. What supports
it beyond the 8 families is a run with a fixed `gamma = 0.65` on all 137
family instances of the four sets, compared with `gamma = 1`:

| sequences per family | instances | mean TC change | mean SP change |
|---|---|---|---|
| fewer than 16 | 38 | +0.8 points | +0.8 points |
| 16 to 21 | 24 | +0.1 | 0.0 |
| 22 to 45 | 75 | -0.9 | -0.5 |

In the first row the worst Pfam instance lost 1.0 TC point and the worst
mini family (BB11005, 14 sequences) lost 4.5 TC points while gaining 2.9 in
SP; in the last row one instance lost 45 TC points. Hence the rule fades
out between 12 and 20 sequences.

Eight families is a very small sample: one family changing moves the mini
TC by more than 0.01, so most single-parameter comparisons there are within
noise. I kept a change when it gained on most sets without a clear loss on
another, or when it fixed a failure I could see in an alignment.

Things that did not help and are left off (still reachable through
`PLAIT_*` environment variables, which exist only for experiments):

- iterative refinement: leave-one-out splits were the harmful part (a
  single sequence breaks away from its subfamily to follow many weak
  cross-subfamily posteriors); random splits were neutral;
- mixing in a local (Smith-Waterman-like) posterior or a single-affine
  partition-function model by root-mean-square: within noise;
- re-estimating posteriors with profile emissions built from
  posterior-weighted neighbour residues: worse on the Pfam set;
- down-weighting consistency intermediates by pair reliability: clearly worse;
- 1 or 3 consistency rounds, different start distributions, other
  substitution temperatures, other gap-open/extend values (each halved and
  doubled): no gain;
- BLOSUM45/50/80 and PAM250 (downloaded from NCBI for the test, not
  shipped): BLOSUM50 or a BLOSUM62+45 mixture gained 1-2 TC points on the 8
  mini families but lost 1-1.5 on both stress sets, so BLOSUM62 stays;
- sharpening posteriors (P^1.4, P^2) or a posterior floor in the profile
  DP: worse; weak posteriors carry signal, which is also why the cutoff went
  from 0.01 to 0.005 (+0.4 TC on the large Pfam families).

Known weakness: a sequence with a long unalignable extension that is only
remotely related to most of the family gets its true posteriors diluted to
about 2/N by the consistency transform, while the small coherent posterior
of "first residue aligned to first residue" survives. The symmetric
termination, the new distance and the gap-aware profile DP reduce this but
the terminal-extension stress set still scores about 5 TC points below the
unmodified families.

Not tested: the hidden benchmark families, and anything GPU-related.

## Speed and memory (8 threads, this machine: AMD EPYC 7543)

| input | wall | peak RSS |
|---|---|---|
| dev/mini, 8 families | 0.7 s total | 88 MB (largest) |
| 142 synthetic sequences x ~450 aa | 4.9 s | 0.67 GB |
| 60 synthetic sequences x ~1500 aa | 6.8 s | 0.53 GB |
| Pfam PF00144 seed, 122 sequences x ~330 aa | 5.3 s | 1.0 GB |
| 90 Pfam seed families, run one after another | 39 s total | |
| 4 sequences x 6000 aa | 1.1 s | 2.5 GB |

The forward matrix is (n+1)(m+2) doubles per thread, so very long sequences
cost memory (two 6000-residue sequences: 288 MB per thread).

Peak memory is otherwise about 35 bytes per stored posterior. Two guards
exist for inputs far beyond the benchmark's family sizes, neither of which
triggers on anything I ran except in a forced test: above 250 sequences the
consistency step drops to one round with a 0.02 cutoff (none above 600),
and if more than 250 million posteriors are stored the cutoff is doubled
until they fit.

Input handling: header lines are written back unchanged; residues are every
non-whitespace character except the gap characters `- ~ . + #`; letters
outside the 20 amino acids are scored as unknown and kept in the output.
Whitespace inside a sequence line is dropped, which the scorer would count
as a changed sequence; FASTA files do not normally contain it.

## Checks

- A copy of `align/` without `bin/` builds with `build.sh` and reproduces the
  mini scores (TC 0.5370, SP 0.7554 from `score_run`).
- Edge inputs give valid output: one sequence, two sequences, empty
  sequences, identical sequences, unrelated sequences, low-complexity
  sequences, four 6000-residue sequences, 300 and 700 sequences.
- An AddressSanitizer + UBSan build ran 200 random small families (including
  empty sequences, 1-4 threads) and four real families with no report.
- The portable and the AVX2 binary wrote byte-identical alignments for all
  51 families compared (8 mini + 43 Pfam-small).

## Commands I ran

```sh
./align/build.sh
# dev/mini self-score (rundev.sh loops run.sh over ../dev/mini/*/in.fasta into dev-output/)
for d in ../dev/mini/*/; do f=$(basename $d); mkdir -p dev-output/$f; \
  ./align/run.sh $d/in.fasta dev-output/$f/out.afa 8; done
python - <<'PY'
import runpy
from pathlib import Path
score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("dev-output"), dev, None))
PY
# Pfam sanity set: python3 fetch_pfam.py 1 260 ; python3 make_ext.py pfam-small pfam-term term
# parameter experiments: PLAIT_<NAME>=value ./align/bin/plaitmsa in.fasta out.afa 8
# sanitizer build: g++ -O1 -g -std=c++17 -pthread -fsanitize=address,undefined src/main.cpp
```

## References (methods read; no code copied, no other aligner called)

- Do, Mahabhashyam, Brudno, Batzoglou. ProbCons: probabilistic
  consistency-based multiple sequence alignment. Genome Res. 2005 (pair-HMM
  posteriors, consistency transformation, published default parameters).
- Liu, Schmidt, Maskell. MSAProbs. Bioinformatics 2010 (weighted
  consistency, weighted profile alignment).
- Thompson, Higgins, Gibson. CLUSTAL W. NAR 1994 (tree-based sequence weights).
- Notredame, Higgins, Heringa. T-Coffee. JMB 2000 (consistency idea).
- Henikoff & Henikoff 1992 (BLOSUM62).
- Edgar. MUSCLE. NAR 2004 (log-expectation profile score, tried and dropped).
- InterPro API, Pfam seed alignments (sanity set only).
