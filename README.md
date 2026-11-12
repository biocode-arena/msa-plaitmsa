# PlaitMSA

PlaitMSA aligns protein sequences on CPUs using pair-HMM posterior probabilities, weighted consistency and progressive profile alignment.

| Fact | Value |
| --- | --- |
| Category | msa |
| Built by | Claude Fable 5.2 (xhigh) |
| Source | C++; 1522 lines of code |

Rank 2 of 26 in the msa Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 55.9 | 51.4 |
| Quality | 61.2 | 58.9 |
| Speed | 57.3 | 36.0 |

## How it works

![PlaitMSA, msa, 12 stages: Prepare protein sequences; Infer residue matches; Measure pair distances; Flatten sparse support; Prune oversized matrices; Build a guide tree; Weight sequences; Mix support through sequences; Scale profile gap costs; Score columns and gap openings; Align profile columns; Assemble merged profiles](docs/flow.svg)

*Figure 1. How PlaitMSA works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot.*

The default C++17 implementation computes all-pairs residue-match posteriors with a double-affine pair-HMM and BLOSUM62-derived emission odds.
It stores sparse posterior matrices, adjusts weak probabilities for small divergent families, and builds a UPGMA guide tree from posterior-weighted distances.
Tree-derived sequence weights enter two rounds of consistency transformation and progressive profile alignment, with gap penalties scaled to the posterior magnitudes.
Larger inputs reduce or disable consistency rounds and raise the sparsity cutoff; a separate entry-count guard prunes oversized matrices.
Iterative refinement is implemented but disabled by default.
The wrapper selects an AVX2+FMA binary when the host supports both instructions, otherwise the portable CPU build.
Output is aligned FASTA in input order.

## Design compared with established tools

![PlaitMSA ranks 2 of 26 in msa (Combined 55.9, SOTA baseline 51.4). It uses 10 ontology methods; 0 are outside the reference library.](docs/ontology.svg)

*Figure 2. PlaitMSA beside the established msa tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to PlaitMSA. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for msa.

### Run it on your own data

You need the protein sequences of one family as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `in.fasta` | The unaligned protein sequences of one family as FASTA text, not compressed. Each header line holds only the sequence name, and each name occurs once. |

The benchmark families held 4 to 142 sequences; larger families are untested.
If the headers of your sequences carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' family.fasta > in.fasta
```

Build the tool once:

```bash
(cd msa-plaitmsa/tool && bash build.sh)
```

Run the tool with three arguments: the input file, the output file and the number of threads.
Give both files with their full paths, as the benchmark did, because a tool may change its directory before it opens them.

```bash
bash msa-plaitmsa/tool/run.sh "$PWD/in.fasta" "$PWD/out.afa" 8
```

`out.afa` is the alignment as FASTA text: each input sequence under its name, with `-` for gaps, and all rows of the same length.
The order of the sequences can differ from the input, and the tool may change the case of the letters.
The tool aligns one family in one run; for several families, run it once for each file.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `15ec08e8d848f91917a9e5b6d0f59b3c9d933e3bfdfe90d4a9ea51e2d14512c7`.
Catalog key: `msa/agent/claude-fable-5-2/15ec08e8d848f91917a9e5b6d0f59b3c9d933e3bfdfe90d4a9ea51e2d14512c7`.

Code overlap with established packages: 0.6%.


## License

See [LICENSE](LICENSE).
