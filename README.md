# Scalable dynamic community detection on temporal graphs

Code for *Scalable dynamic community detection on temporal graphs using graph neural networks* (Zhong, Mondragón, Clegg).

![Overview of the dynamic clustering framework](docs/framework.png)

## Summary

The method assigns a community label to every observed **node-time instance** (u, t) of a link stream, so a node can change community over time. A TGAT encoder maps each node-time instance to an embedding. For each mini-batch, a centre time is sampled and a local **diffusion affinity matrix** is built from the time-weighted interactions around it. The encoder is trained with two signals derived from this matrix:

- **Contrastive learning**: pull together node-times with high diffusion affinity and push apart the rest.
- **Structure matching**: align pairwise similarities of the embeddings with those of CountSketch-compressed diffusion distributions.

After training, K-means on the node-time embeddings gives the dynamic communities. Unlike the original causal TGAT, the encoder uses neighbours on both sides of t, including interactions at t itself, because the task is offline clustering.

## Model selection

The temporal kernel (tau, cutoff), the training checkpoint and the number of communities K are chosen by **longitudinal modularity** of the resulting partition, which is computed from the link stream alone. Ground-truth labels are never read during training or selection. If they are available, they are used once, after the final partition is saved, to report AMI / ARI. `--selection ami` instead selects by AMI against the ground truth; this leaks labels and is meant only for diagnostics.

## Requirements

Python 3.11+ with `torch`, `numpy`, `pandas`, `scikit-learn`. Longitudinal modularity comes from the bundled `lago/` folder, a minimal copy of the lago package (only the modules needed to compute it).

## Quick start

```bash
PYTHON=python bash run_example.sh
```

This trains on a demo file. 

## Input and output

The input CSV needs `source`, `destination` (or `target`) and `timestamp` columns. Ground-truth labels go in `source_commu` and `destination_commu`, either in the input file itself or in a same-named file under `--ground-truth-dir`.

Each input gets a folder under `--output-root` containing:

- `node-time-communities.csv`: one community per (node, timestamp).
- `edge-partition.csv`: the same partition in the `evaluation.py` edge format.
- `best-model.pt`, `best-embeddings.npy`: the selected encoder and its embeddings.
- `pilot-search.csv`, `full-search.csv`, `summary.json`: per-checkpoint scores and the run summary.

## Main options

| Option | Default | Meaning |
|---|---|---|
| `--n-clusters` | `5,10,15,20` | Candidate numbers of communities K; selection picks one |
| `--selection` | `lm` | `lm` (longitudinal modularity) or `ami` |
| `--lago-dir` | bundled `lago/` | Folder of the lago package |
| `--diffusion-order` | 2 | Random-walk steps in the diffusion matrix |
| `--local-loss-weight`, `--pairwise-loss-weight` | 1.0, 1.0 | Weights of the contrastive and structure-matching losses |
| `--full-epochs` | 10 | Training epochs per selected configuration |
| `--device` | `cpu` | `cpu`, `mps` or `cuda` |