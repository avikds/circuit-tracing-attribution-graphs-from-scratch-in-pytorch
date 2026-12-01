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

## Results

```
Two-hop lookup: prompt [x, f, g], answer g(f(x)). 16 subjects, 8 entities, 4 first-hop and 4 second-hop relations: 256 prompts, 192 for training and 64 held out.

[1] Train a 2-layer Transformer (d_model 32, 1 head, MLP width 128)   [0s]
    accuracy of the answer: 100.0% on training prompts, 92.2% on held-out prompts
    a held-out prompt is a combination (x, f, g) never seen in training, so a model that only memorised whole prompts would score near chance (12.5%) on them

[2] Transcoders on 768 token positions: 256 features per layer, 4000 steps, lambda ramped 0 -> 1.0, c = 2.0   [10s]
    cross-layer (CLT)  loss 65.51 -> 1.797   normalised MSE per layer 3.6% 2.1%   L0 per layer 2.1 0.6   never active 393/512   replacement model top-1 match 93.4%
    per-layer (PLT)    loss 65.47 -> 2.749   normalised MSE per layer 4.8% 4.5%   L0 per layer 1.7 1.5   never active 377/512   replacement model top-1 match 85.9%
    paper, largest 18L cross-layer transcoder (10M features): normalised MSE about 11.5%, L0 88, replacement model top-1 match 50%
    features that never fire are dead; the paper adds a pre-activation loss against them for its largest model, which this project leaves out

[3] One held-out prompt: [x0, f0, g1], middle entity e4 (hidden), answer e3   [50s]
    on 43 of 64 held-out prompts a layer-0 feature active at the f position fires on that prompt's middle entity in at least 80% of the prompts it is active on; this is the first of them
    the model's top token: e3 with probability 0.813
    replacement model (features only, live attention): top token e3, largest logit gap to the model 0.843
    local replacement model (frozen attention and denominators, error nodes): largest logit gap 9.5e-07; the error nodes carry 1.7% of the squared norm of the MLP outputs on this prompt

[4] Attribution graph of the prompt   [50s]
    nodes: 3 embeddings, 9 active features, 6 error nodes, 10 output node(s); 188 edges
    every feature's incoming edges sum to its pre-activation and every output node's to its logit minus the mean logit: largest gap 1.8e-06

[5] Influence, pruning (node threshold 0.8, edge threshold 0.98) and graph scores   [50s]
    this prompt: features 9 -> 2, edges 188 -> 30
    this prompt: replacement score 0.92 -> 0.68, completeness score 0.96 -> 0.78 (unpruned -> pruned, pruned features counted as error)
    mean over 24 held-out prompts            replacement   completeness   features kept      edges kept
      cross-layer  unpruned                   0.91          0.95          8.1            177.2
      cross-layer  pruned                     0.60          0.73          2.4             33.2
      cross-layer  paper 18L, 10M, unpruned   paper 0.61    paper 0.80
      per-layer    unpruned                   0.90          0.94         10.4            189.5
      per-layer    pruned                     0.59          0.74          2.5             35.8
      per-layer    paper 18L, 10M, unpruned   paper 0.37    paper 0.78
    cross-layer minus per-layer replacement score, unpruned: +0.02 here, +0.24 in the paper

[6] What the pruned graph says   [51s]
    kept features with the largest logit influence, and the label each is most selective for over all 256 prompts:
      feature[layer 1, pos 2, #5]      influence 0.311   active on   8 prompts, 100% of them with second relation = g1, middle = e4 and answer = e3
      feature[layer 0, pos 1, #236]    influence 0.159   active on   4 prompts, 100% of them with subject = x0, first relation = f0 and middle = e4
    the strongest path embedding -> layer-0 feature -> layer-1 feature -> output:
      emb[x0 @ pos 0]                  -> feature[layer 0, pos 1, #236]    edge +3.120 (92% of the target's input)
      feature[layer 0, pos 1, #236]    -> feature[layer 1, pos 2, #5]      edge +1.714 (28% of the target's input)   [subject = x0, first relation = f0 and middle = e4, 100% of 4 prompts]
      feature[layer 1, pos 2, #5]      -> logit[e3]                        edge +3.977 (36% of the target's input)   [second relation = g1, middle = e4 and answer = e3, 100% of 8 prompts]

[7] Constrained patching on the real model: multiply features by -1 in layer 0 only   [51s]
    layer 0, position 1 has 2 active features; 1 fire on the middle entity e4 in at least 80% of their prompts
      feature[layer 0, pos 1, #236]: 100% of 4 prompts, 1 (x, f) pair(s), 1 subject(s), 1 first relation(s)
    inhibit the middle-entity features (1): P(e3) 0.813 -> 0.005, top token e5
      feature[layer 1, pos 2, #5] pre-activation +3.774 -> +0.943; the graph's edges predict +0.347, and with frozen denominators the model gives +0.347
    inhibit the other features there (1): P(e3) 0.813 -> 0.471, top token e3
      feature[layer 1, pos 2, #5] pre-activation +3.774 -> +2.793; the graph's edges predict +3.007, and with frozen denominators the model gives +3.007
    the edge prediction is exact once the denominators are frozen, as the paper notes for direct edges; what the patch tests is the knock-on effect on the output
    ablating each of 68 features on 8 prompts (factor 0, its own layer only): Spearman correlation of the KL divergence it causes with
      logit influence 0.84   direct edge to the top output 0.75   activation 0.33
      (the paper reports influence as the best predictor of the three, then the direct edge, then activation)

Where this differs from the paper:
  - Scale. The paper traces an 18-layer language model and Claude 3.5 Haiku with up to 30 million features trained on billions of tokens. This is a 2-layer model, 768 token positions and 512 features, so the reconstruction error is far lower and the scores far higher than the paper's. They are not comparable numbers.
  - Cross-layer against per-layer. The paper's main quantitative result is a much higher replacement score for cross-layer transcoders (0.61 against 0.37). With two layers a feature of layer 0 has one extra decoder and there are no long chains of amplification to collapse, so no such gap should be expected here: read the difference printed in [5] as it is.
  - The model had help. An extra training loss asks layer 0 to compute the middle entity where f is read, so that the circuit is known in advance. A language model gets no such loss.
  - Features are not all clean. The percentages in [6] show that some features mix several labels; the paper discusses the same problem for real features.
  - A layer-0 feature reads the stream before layer 0's MLP, where only x and f are present, so a feature at the f position that is selective for a middle entity is a detector of one or a few (x, f) pairs that lead to it, not an abstract concept of the entity; the pair counts in [7] show how many. Its decoder is what writes the middle entity.
  - Attention is frozen everywhere, as in the paper: nothing here explains why a position attends where it does.

total 51s
```
