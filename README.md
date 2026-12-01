# Circuit Tracing: Attribution Graphs from Scratch in PyTorch

Circuit Tracing: Revealing Computational Graphs in Language Models (Ameisen et al., Anthropic, 2025), rebuilt in PyTorch at CPU scale. A two-layer Transformer learns a two-hop lookup, g(f(x)), whose middle entity f(x) is never written in the prompt. You record its forward pass, write the JumpReLU with a straight-through gradient, and build and train a cross-layer transcoder: sparse features that read the residual stream in one layer and write to the MLP outputs of that layer and every later one, trained with the paper's reconstruction loss and tanh sparsity penalty. Then you build the replacement model, the local replacement model for one prompt (frozen attention patterns and normalisation denominators, plus error nodes, so that it matches the real model exactly), and the attribution graph: one backward pass per target node, edge weight = source activation times virtual weight. You compute the indirect influence matrix, prune nodes and edges with the paper's thresholds, score the graph with the replacement and completeness scores, and check a path of the graph by constrained patching on the real model. The final script does all of this for a cross-layer transcoder and for per-layer transcoders, prints the results next to the paper's numbers, and states plainly where a toy model differs from an 18-layer language model.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** run_with_cache
- [x] **2.** jumprelu
- [x] **3.** CrossLayerTranscoder
- [x] **4.** clt_loss
- [x] **5.** train_clt
- [x] **6.** replacement_forward
- [x] **7.** local_replacement
- [x] **8.** frozen_gradients
- [x] **9.** attribution_graph
- [x] **10.** logit_influence
- [x] **11.** prune_graph
- [x] **12.** graph_scores
- [x] **13.** constrained_patch

---

Built on Deep-ML.
