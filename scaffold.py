"""
Circuit Tracing: Attribution Graphs from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Circuit Tracing: Attribution Graphs from Scratch in PyTorch (Ameisen et al., Anthropic, 2025).

Story: train a 2-layer Transformer on a two-hop lookup, g(f(x)), whose middle entity f(x) is never
written in the prompt; record its activations; train a cross-layer transcoder and, for comparison,
per-layer transcoders on its MLPs; build the local replacement model of one held-out prompt and check
that it matches the model exactly; compute the attribution graph, node influence, the pruned graph
and the replacement and completeness scores; read the two-hop circuit off the graph; and test it by
constrained patching on the real model. The paper does this for an 18-layer language model and for
Claude 3.5 Haiku with up to 30 million features; here everything is a toy on one CPU, so each number
is printed next to the paper's as a comparison of method, not a reproduction.
"""
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_task(n_subjects=16, n_middle=8, n_relations=4, holdout=0.25, seed=0):
    """The two-hop lookup task. A prompt is three tokens [x, f, g] and the answer is g(f(x)).

    x is one of n_subjects subjects. f is one of n_relations first-hop relations: a fixed random map from subjects to
    n_middle entities that sends the same number of subjects to each entity. g is one of n_relations second-hop
    relations: a fixed random permutation of the entities. The middle entity f(x) is never written in the prompt.
    Token ids: subject x -> x; entity e -> n_subjects + e; first-hop relation i -> n_subjects + n_middle + i;
    second-hop relation j -> n_subjects + n_middle + n_relations + j.
    Returns a dict:
      "prompts" (P, 3) int64, every (x, f, g) combination;  "answers" (P,) int64, the token of g(f(x));
      "middle" (P,) int64, the token of f(x);
      "train" and "test": index tensors that split the P prompts (a fraction holdout of them is the test split);
      "first" (n_relations, n_subjects) and "second" (n_relations, n_middle): the maps, as entity numbers;
      "n_vocab": n_subjects + n_middle + 2 * n_relations."""
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(n_subjects) % n_middle
    first = torch.stack([base[torch.randperm(n_subjects, generator=g)] for _ in range(n_relations)])
    second = torch.stack([torch.randperm(n_middle, generator=g) for _ in range(n_relations)])
    prompts, answers, middle = [], [], []
    for x in range(n_subjects):
        for i in range(n_relations):
            for j in range(n_relations):
                b = int(first[i, x])
                prompts.append([x, n_subjects + n_middle + i, n_subjects + n_middle + n_relations + j])
                middle.append(n_subjects + b)
                answers.append(n_subjects + int(second[j, b]))
    order = torch.randperm(len(prompts), generator=g)
    n_test = int(round(holdout * len(prompts)))
    return {"prompts": torch.tensor(prompts), "answers": torch.tensor(answers), "middle": torch.tensor(middle),
            "train": order[n_test:].sort().values, "test": order[:n_test].sort().values,
            "first": first, "second": second, "n_vocab": n_subjects + n_middle + 2 * n_relations}


def center(x):
    """Subtract the mean over the last axis (the linear half of a layer norm)."""
    return x - x.mean(-1, keepdim=True)


def norm_denominator(x, eps=1e-5):
    """The layer-norm denominator of x: sqrt(variance over the last axis + eps), shape (..., 1)."""
    return (center(x).pow(2).mean(-1, keepdim=True) + eps).sqrt()


class Transformer(nn.Module):
    """A small decoder-only Transformer with no bias on any path that crosses the residual stream.

    Layer l does, for a residual stream x of shape (B, T, d_model):
        n = center(x) / norm_denominator(x)
        P = self.attention_pattern(l, n)                  (B, n_heads, T, T), causal
        x = x + self.attention_output(l, n, P)            x is now the MLP's read point
        x = x + self.mlp(l, x)                            the MLP applies its own layer norm inside
    and the logits are self.unembed(center(x) / norm_denominator(x)) after the last layer."""

    def __init__(self, n_vocab, n_ctx, n_layers, d_model, n_heads, d_mlp):
        super().__init__()
        self.n_vocab, self.n_ctx, self.n_layers, self.d_model, self.n_heads = n_vocab, n_ctx, n_layers, d_model, n_heads
        self.tok = nn.Embedding(n_vocab, d_model)
        self.pos = nn.Embedding(n_ctx, d_model)
        self.qk = nn.ModuleList([nn.Linear(d_model, 2 * d_model, bias=False) for _ in range(n_layers)])
        self.ov = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.proj = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_layers)])
        self.fc = nn.ModuleList([nn.Linear(d_model, d_mlp) for _ in range(n_layers)])
        self.out = nn.ModuleList([nn.Linear(d_mlp, d_model) for _ in range(n_layers)])
        self.unembed = nn.Linear(d_model, n_vocab, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, 0.0, 0.02 if p.shape[0] in (n_vocab, n_ctx) and p.shape[1] == d_model else 1.0 / math.sqrt(p.shape[1]))

    def embed(self, tokens):
        """Token embedding plus position embedding: (B, T) -> (B, T, d_model)."""
        return self.tok(tokens) + self.pos(torch.arange(tokens.shape[-1]))

    def _heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

    def attention_pattern(self, l, n):
        """Causal attention weights of layer l from the normalised stream n: (B, n_heads, T, T), rows sum to 1."""
        q, k = self.qk[l](n).split(self.d_model, dim=-1)
        q, k = self._heads(q), self._heads(k)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        T = n.shape[1]
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        return scores.masked_fill(future, float("-inf")).softmax(-1)

    def attention_output(self, l, n, pattern):
        """What layer l's attention adds to the stream, given the pattern: linear in n. (B, T, d_model)."""
        v = self._heads(self.ov[l](n))
        mixed = (pattern @ v).transpose(1, 2).reshape(n.shape)
        return self.proj[l](mixed)

    def mlp(self, l, x):
        """Layer l's MLP output for the stream x at its read point (its layer norm is inside)."""
        return self.out[l](F.gelu(self.fc[l](center(x) / norm_denominator(x))))

    def forward(self, tokens):
        x = self.embed(tokens)
        for l in range(self.n_layers):
            n = center(x) / norm_denominator(x)
            x = x + self.attention_output(l, n, self.attention_pattern(l, n))
            x = x + self.mlp(l, x)
        return self.unembed(center(x) / norm_denominator(x))


def train_transformer(model, task, steps=1000, lr=3e-3, weight_decay=4.0, middle_weight=1.0):
    """Train on the task's training prompts: full batch, AdamW, linear warmup then cosine decay.

    The loss is the cross-entropy of the answer at the last position plus middle_weight times the cross-entropy of
    the middle entity f(x), read with the unembedding from the stream after layer 0 at the position of f. The second
    term asks layer 0 to work out f(x) where f is read, so that the second hop can start from it.
    Returns (train accuracy, test accuracy) of the answer at the last position."""
    idx = task["train"]
    x, y, mid = task["prompts"][idx], task["answers"][idx], task["middle"][idx]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for s in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / steps))
        h = model.embed(x)
        early = None
        for l in range(model.n_layers):
            n = center(h) / norm_denominator(h)
            h = h + model.attention_output(l, n, model.attention_pattern(l, n))
            h = h + model.mlp(l, h)
            if l == 0:
                early = model.unembed(center(h) / norm_denominator(h))[:, 1]
        logits = model.unembed(center(h) / norm_denominator(h))[:, -1]
        loss = F.cross_entropy(logits, y) + middle_weight * F.cross_entropy(early, mid)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hit = (model(task["prompts"])[:, -1].argmax(-1) == task["answers"]).float()
    return float(hit[task["train"]].mean()), float(hit[task["test"]].mean())


PAPER = {"replacement_clt": 0.61, "completeness_clt": 0.80, "replacement_plt": 0.37, "completeness_plt": 0.78,
         "nmse": 0.115, "l0": 88, "top1": 0.50}
N_SUBJECTS, N_MIDDLE, N_RELATIONS = 16, 8, 4
N_LAYERS, D_MODEL, N_HEADS, D_MLP = 2, 32, 1, 128
N_FEATURES, CLT_STEPS, LAM, C, CLT_LR = 256, 4000, 1.0, 2.0, 3e-3


def section(title, t0):
    print(f"\n{title}   [{time.time() - t0:.0f}s]")


def name(task, token):
    """A readable name for a token id: x3 (subject), e5 (entity), f1 / g2 (first-hop / second-hop relation)."""
    token = int(token)
    if token < N_SUBJECTS:
        return f"x{token}"
    if token < N_SUBJECTS + N_MIDDLE:
        return f"e{token - N_SUBJECTS}"
    if token < N_SUBJECTS + N_MIDDLE + N_RELATIONS:
        return f"f{token - N_SUBJECTS - N_MIDDLE}"
    return f"g{token - N_SUBJECTS - N_MIDDLE - N_RELATIONS}"


def node_name(task, tokens, node):
    if node[0] == "emb":
        return f"emb[{name(task, tokens[node[1]])} @ pos {node[1]}]"
    if node[0] == "feature":
        return f"feature[layer {node[1]}, pos {node[2]}, #{node[3]}]"
    if node[0] == "error":
        return f"error[layer {node[1]}, pos {node[2]}]"
    return f"logit[{name(task, node[1])}]"


def clt_report(model, clt, task, xs, ys):
    """Normalised reconstruction error and L0 per layer, dead features, and how often the replacement model's top
    token is the model's top token."""
    with torch.no_grad():
        acts = clt.encode(xs)
        y_hat = clt.decode(acts)
        nmse = ((y_hat - ys).pow(2).sum((1, 2)) / ys.pow(2).sum((1, 2))).tolist()
        l0 = (acts > 0).float().sum(-1).mean(-1).tolist()
        dead = int(((acts > 0).sum(1) == 0).sum())
        same = (replacement_forward(model, clt, task["prompts"])[:, -1].argmax(-1)
                == model(task["prompts"])[:, -1].argmax(-1)).float().mean()
    return nmse, l0, dead, float(same)


def kinds(nodes):
    is_emb = torch.tensor([n[0] == "emb" for n in nodes])
    is_feature = torch.tensor([n[0] == "feature" for n in nodes])
    is_error = torch.tensor([n[0] == "error" for n in nodes])
    return is_emb, is_feature, is_error


def average_scores(model, clt, task, prompts):
    """Mean replacement and completeness score of the unpruned and of the pruned graph, and mean node counts."""
    rows = []
    for p in prompts:
        graph = attribution_graph(model, clt, task["prompts"][p])
        is_emb, is_feature, is_error = kinds(graph["nodes"])
        keep, edges = prune_graph(graph["A"], graph["logit_weights"], is_feature)
        full = graph_scores(graph["A"], graph["logit_weights"], is_emb, is_error)
        pruned = graph_scores(graph["A"], graph["logit_weights"], is_emb, is_error | ~keep)
        rows.append([full[0], full[1], pruned[0], pruned[1], float(is_feature.sum()), float((is_feature & keep).sum()),
                     float((graph["A"] != 0).sum()), float(edges.sum())])
    return torch.tensor(rows).mean(0).tolist()


def spearman(a, b):
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-12))


def main():
    t0 = time.time()
    torch.set_num_threads(1)

    # ---- 1. The model ----
    task = make_task(N_SUBJECTS, N_MIDDLE, N_RELATIONS, holdout=0.25, seed=0)
    torch.manual_seed(0)
    model = Transformer(task["n_vocab"], 3, N_LAYERS, D_MODEL, N_HEADS, D_MLP)
    print(f"Two-hop lookup: prompt [x, f, g], answer g(f(x)). {N_SUBJECTS} subjects, {N_MIDDLE} entities,"
          f" {N_RELATIONS} first-hop and {N_RELATIONS} second-hop relations: {len(task['prompts'])} prompts,"
          f" {len(task['train'])} for training and {len(task['test'])} held out.")
    section(f"[1] Train a {N_LAYERS}-layer Transformer (d_model {D_MODEL}, {N_HEADS} head, MLP width {D_MLP})", t0)
    train_acc, test_acc = train_transformer(model, task)
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"    accuracy of the answer: {100 * train_acc:.1f}% on training prompts, {100 * test_acc:.1f}% on held-out"
          " prompts")
    print("    a held-out prompt is a combination (x, f, g) never seen in training, so a model that only memorised"
          " whole prompts would score near chance (12.5%) on them")

    # ---- 2. Transcoders ----
    cache = run_with_cache(model, task["prompts"])
    xs = torch.stack(cache["resid_mid"]).flatten(1, 2)
    ys = torch.stack(cache["mlp_out"]).flatten(1, 2)
    section(f"[2] Transcoders on {xs.shape[1]} token positions: {N_FEATURES} features per layer, {CLT_STEPS} steps,"
            f" lambda ramped 0 -> {LAM}, c = {C}", t0)
    results = {}
    for label, cross in (("cross-layer (CLT)", True), ("per-layer (PLT)", False)):
        torch.manual_seed(0)
        clt = CrossLayerTranscoder(N_LAYERS, D_MODEL, N_FEATURES, cross_layer=cross)
        history = train_clt(clt, xs, ys, CLT_STEPS, LAM, C, lr=CLT_LR, batch_size=256, seed=0)
        for p in clt.parameters():
            p.requires_grad_(False)
        nmse, l0, dead, same = clt_report(model, clt, task, xs, ys)
        results[label] = clt
        print(f"    {label:18s} loss {history[0]['mse']:.2f} -> {history[-1]['mse']:.3f}   normalised MSE per layer "
              + " ".join(f"{100 * v:.1f}%" for v in nmse) + "   L0 per layer " + " ".join(f"{v:.1f}" for v in l0)
              + f"   never active {dead}/{N_LAYERS * N_FEATURES}   replacement model top-1 match {100 * same:.1f}%")
    print(f"    paper, largest 18L cross-layer transcoder (10M features): normalised MSE about {100 * PAPER['nmse']:.1f}%,"
          f" L0 {PAPER['l0']}, replacement model top-1 match {100 * PAPER['top1']:.0f}%")
    print("    features that never fire are dead; the paper adds a pre-activation loss against them for its largest"
          " model, which this project leaves out")
    clt, plt = results["cross-layer (CLT)"], results["per-layer (PLT)"]

    # ---- 3. The local replacement model for one prompt ----
    # Which layer-0 features at the f position (position 1) are selective for a middle entity, over all prompts?
    # The prompt traced below is the first held-out prompt on which one of them is active, so that the graph has a
    # middle-entity node to find; how many held-out prompts have one is printed, so the choice is visible.
    with torch.no_grad():
        all_acts = clt.encode(torch.stack(cache["resid_mid"]))
    on_f = all_acts[0, :, 1] > 0                                                      # (prompts, features)
    per_middle = torch.stack([(on_f & (task["middle"] == N_SUBJECTS + e)[:, None]).sum(0) for e in range(N_MIDDLE)], 1)
    share_f = per_middle.float() / on_f.sum(0).clamp(min=1)[:, None]                  # (features, entities)
    has_hop = [bool((on_f[q] & (share_f[:, int(task["middle"][q]) - N_SUBJECTS] >= 0.8)).any()) for q in task["test"].tolist()]
    p = int(task["test"][has_hop.index(True)]) if any(has_hop) else int(task["test"][0])
    tokens = task["prompts"][p]
    answer, middle = int(task["answers"][p]), int(task["middle"][p])
    section(f"[3] One held-out prompt: [{', '.join(name(task, t) for t in tokens)}], middle entity {name(task, middle)}"
            f" (hidden), answer {name(task, answer)}", t0)
    print(f"    on {sum(has_hop)} of {len(has_hop)} held-out prompts a layer-0 feature active at the f position fires on that"
          " prompt's middle entity in at least 80% of the prompts it is active on; this is the first of them"
          if any(has_hop) else "    no held-out prompt has a layer-0 feature at the f position that is 80% selective for its middle"
          " entity, so the first held-out prompt is used")
    logits = cache["logits"][p, -1]
    probs = logits.softmax(-1)
    print(f"    the model's top token: {name(task, probs.argmax())} with probability {float(probs.max()):.3f}")
    local = local_replacement(model, clt, tokens)
    rep = replacement_forward(model, clt, tokens[None])[0, -1]
    err_share = (local["errors"].pow(2).sum() / torch.stack(cache["mlp_out"])[:, p].pow(2).sum())
    print(f"    replacement model (features only, live attention): top token {name(task, rep.argmax())}, largest logit"
          f" gap to the model {float((rep - logits).abs().max()):.3f}")
    print(f"    local replacement model (frozen attention and denominators, error nodes): largest logit gap"
          f" {float((local['logits'][-1] - logits).abs().max()):.1e}; the error nodes carry"
          f" {100 * float(err_share):.1f}% of the squared norm of the MLP outputs on this prompt")

    # ---- 4. The attribution graph ----
    section("[4] Attribution graph of the prompt", t0)
    graph = attribution_graph(model, clt, tokens)
    A, nodes, weights = graph["A"], graph["nodes"], graph["logit_weights"]
    is_emb, is_feature, is_error = kinds(nodes)
    is_logit = weights > 0
    index = {n: i for i, n in enumerate(nodes)}
    gap = 0.0
    for i, n in enumerate(nodes):
        if n[0] == "feature":
            gap = max(gap, abs(float(A[i].sum() - local["preacts"][n[1], n[2], n[3]])))
        if n[0] == "logit":
            gap = max(gap, abs(float(A[i].sum() - (logits[n[1]] - logits.mean()))))
    print(f"    nodes: {int(is_emb.sum())} embeddings, {int(is_feature.sum())} active features, {int(is_error.sum())}"
          f" error nodes, {int(is_logit.sum())} output node(s); {int((A != 0).sum())} edges")
    print(f"    every feature's incoming edges sum to its pre-activation and every output node's to its logit minus the"
          f" mean logit: largest gap {gap:.1e}")

    # ---- 5. Influence, pruning, scores ----
    section("[5] Influence, pruning (node threshold 0.8, edge threshold 0.98) and graph scores", t0)
    influence = logit_influence(A, weights)
    keep, edges = prune_graph(A, weights, is_feature)
    full = graph_scores(A, weights, is_emb, is_error)
    pruned = graph_scores(A, weights, is_emb, is_error | ~keep)
    print(f"    this prompt: features {int(is_feature.sum())} -> {int((is_feature & keep).sum())}, edges"
          f" {int((A != 0).sum())} -> {int(edges.sum())}")
    print(f"    this prompt: replacement score {full[0]:.2f} -> {pruned[0]:.2f}, completeness score {full[1]:.2f} ->"
          f" {pruned[1]:.2f} (unpruned -> pruned, pruned features counted as error)")
    sample = task["test"][:24].tolist()
    print(f"    mean over {len(sample)} held-out prompts            replacement   completeness   features kept      edges kept")
    gap = {}
    for label, model_clt, key in (("cross-layer", clt, "clt"), ("per-layer", plt, "plt")):
        s = average_scores(model, model_clt, task, sample)
        gap[key] = s[0]
        print(f"      {label:12s} unpruned                   {s[0]:.2f}          {s[1]:.2f}        {s[4]:5.1f}          {s[6]:7.1f}")
        print(f"      {label:12s} pruned                     {s[2]:.2f}          {s[3]:.2f}        {s[5]:5.1f}          {s[7]:7.1f}")
        print(f"      {label:12s} paper 18L, 10M, unpruned   paper {PAPER['replacement_' + key]:.2f}    paper {PAPER['completeness_' + key]:.2f}")
    print(f"    cross-layer minus per-layer replacement score, unpruned: {gap['clt'] - gap['plt']:+.2f} here,"
          f" {PAPER['replacement_clt'] - PAPER['replacement_plt']:+.2f} in the paper")

    # ---- 6. Read the circuit off the pruned graph ----
    section("[6] What the pruned graph says", t0)
    labels = {"subject": task["prompts"][:, 0], "first relation": task["prompts"][:, 1],
              "second relation": task["prompts"][:, 2], "middle": task["middle"], "answer": task["answers"]}

    def describe(n):
        """The label(s) a feature is most selective for: ("kind = token" for every label tied at the top share, that
        share of its active prompts, the number of prompts it is active on). A feature that fires on one (x, f) pair
        only is 100% selective for its subject, its first relation and its middle entity at once, and all three
        are listed."""
        on = all_acts[n[1], :, n[2], n[3]] > 0
        found = []
        for kind, values in labels.items():
            if int(on.sum()):
                tokens_on, counts = values[on].unique(return_counts=True)
                found.append((float(counts.max()) / int(on.sum()), f"{kind} = {name(task, tokens_on[counts.argmax()])}"))
        share = max((s for s, _ in found), default=0.0)
        tied = [label for s, label in found if s > share - 1e-9]
        text = ", ".join(tied[:-1]) + " and " + tied[-1] if len(tied) > 1 else (tied[0] if tied else "nothing")
        return text, share, int(on.sum())

    kept = sorted(((float(influence[i]), n) for i, n in enumerate(nodes) if n[0] == "feature" and keep[i]), reverse=True)
    print("    kept features with the largest logit influence, and the label each is most selective for over all"
          f" {len(task['prompts'])} prompts:")
    for score, n in kept[:8]:
        text, share, count = describe(n)
        print(f"      {node_name(task, tokens, n):32s} influence {score:.3f}   active on {count:3d} prompts,"
              f" {100 * share:3.0f}% of them with {text}")
    normed = A.abs() / A.abs().sum(1, keepdim=True).clamp(min=1e-8)
    top = int(is_logit.nonzero()[0])

    def strongest_path(position=None):
        """embedding -> layer-0 feature -> layer-1 feature -> top output with the largest product of normalised edge
        weights; position, if given, is where the layer-0 feature must be."""
        best = None
        for b in is_feature.nonzero().flatten().tolist():
            for a in is_feature.nonzero().flatten().tolist():
                if nodes[a][1] < nodes[b][1] and position in (None, nodes[a][2]):
                    e = int((normed[a] * is_emb).argmax())
                    strength = float(normed[top, b] * normed[b, a] * normed[a, e])
                    if strength > 0 and (best is None or strength > best[0]):
                        best = (strength, [e, a, b, top])
        return best

    # a layer-0 feature at position 0 reads one embedding only, so its first edge is always 100% of its input; the
    # path through the f position, where layer 0 was trained to work out the middle entity, is printed as well
    paths = [("the strongest path embedding -> layer-0 feature -> layer-1 feature -> output:", strongest_path())]
    if paths[0][1] and nodes[paths[0][1][1][1]][2] != 1:
        paths.append(("the strongest path whose layer-0 feature is at the f position (position 1):", strongest_path(1)))
    for title, best in paths:
        if not best:
            continue
        print(f"    {title}")
        for src, dst in zip(best[1][:-1], best[1][1:]):
            extra = ""
            if nodes[src][0] == "feature":
                text, share, count = describe(nodes[src])
                extra = f"   [{text}, {100 * share:.0f}% of {count} prompts]"
            print(f"      {node_name(task, tokens, nodes[src]):32s} -> {node_name(task, tokens, nodes[dst]):32s} edge"
                  f" {float(A[dst, src]):+.3f} ({100 * float(normed[dst, src]):.0f}% of the target's input){extra}")

    # ---- 7. Check the graph with interventions on the real model ----
    section("[7] Constrained patching on the real model: multiply features by -1 in layer 0 only", t0)
    base_p = float(probs[answer])
    at_f = [n for i, n in enumerate(nodes) if n[0] == "feature" and n[1] == 0 and n[2] == 1]

    def middle_share(n):
        """Of the prompts a feature is active on, the share whose middle entity is this prompt's."""
        on = all_acts[n[1], :, n[2], n[3]] > 0
        return float((task["middle"][on] == middle).float().mean()) if int(on.sum()) else 0.0

    hop = [n for n in at_f if middle_share(n) >= 0.8]
    print(f"    layer 0, position 1 has {len(at_f)} active features; {len(hop)} fire on the middle entity"
          f" {name(task, middle)} in at least 80% of their prompts")
    if not hop and at_f:
        hop = [max(at_f, key=middle_share)]
        print(f"    none passes 80%, so the most selective one is used ({100 * middle_share(hop[0]):.0f}%)")
    for n in hop:
        on = all_acts[n[1], :, n[2], n[3]] > 0
        pairs = {(int(a), int(b)) for a, b in task["prompts"][on][:, :2].tolist()}
        print(f"      {node_name(task, tokens, n)}: {100 * middle_share(n):.0f}% of {int(on.sum())} prompts, {len(pairs)}"
              f" (x, f) pair(s), {len({a for a, _ in pairs})} subject(s), {len({b for _, b in pairs})} first relation(s)")
    rest = [n for n in at_f if n not in hop]
    late = [n for s_, n in kept if n[1] == 1 and n[2] == 2][:3]
    for label, group in (("the middle-entity features", hop), ("the other features there", rest)):
        if not group:
            continue
        factors = {n[1:]: -1.0 for n in group}
        out = constrained_patch(model, clt, tokens, factors, end_layer=0)
        frozen = constrained_patch(model, clt, tokens, factors, end_layer=0, freeze_norm=True)
        new_p = out["logits"].softmax(-1)
        print(f"    inhibit {label} ({len(group)}): P({name(task, answer)}) {base_p:.3f} -> {float(new_p[answer]):.3f},"
              f" top token {name(task, new_p.argmax())}")
        for n in late:
            before = float(local["preacts"][n[1], n[2], n[3]])
            after = float(clt.preactivation(1, out["resid_mid"][1])[n[2], n[3]])
            after_frozen = float(clt.preactivation(1, frozen["resid_mid"][1])[n[2], n[3]])
            predicted = before - 2 * sum(float(A[index[n], index[m]]) for m in group)
            print(f"      {node_name(task, tokens, n)} pre-activation {before:+.3f} -> {after:+.3f}; the graph's edges"
                  f" predict {predicted:+.3f}, and with frozen denominators the model gives {after_frozen:+.3f}")
    print("    the edge prediction is exact once the denominators are frozen, as the paper notes for direct edges; what the"
          " patch tests is the knock-on effect on the output")

    # influence against ablation effect, over several prompts
    infl, direct, act, effect = [], [], [], []
    for q in task["test"][:8].tolist():
        g = attribution_graph(model, clt, task["prompts"][q])
        score = logit_influence(g["A"], g["logit_weights"])
        base = cache["logits"][q, -1].log_softmax(-1)
        first_logit = int((g["logit_weights"] > 0).nonzero()[0])
        for i, n in enumerate(g["nodes"]):
            if n[0] != "feature":
                continue
            out = constrained_patch(model, clt, task["prompts"][q], {n[1:]: 0.0}, end_layer=n[1])
            new = out["logits"].log_softmax(-1)
            effect.append(float((base.exp() * (base - new)).sum()))
            infl.append(float(score[i]))
            direct.append(float(g["A"][first_logit, i].abs()))
            act.append(float(g["local"]["acts"][n[1], n[2], n[3]]))
    effect = torch.tensor(effect)
    print(f"    ablating each of {len(effect)} features on 8 prompts (factor 0, its own layer only): Spearman correlation of"
          f" the KL divergence it causes with")
    print(f"      logit influence {spearman(torch.tensor(infl), effect):.2f}   direct edge to the top output"
          f" {spearman(torch.tensor(direct), effect):.2f}   activation {spearman(torch.tensor(act), effect):.2f}")
    print("      (the paper reports influence as the best predictor of the three, then the direct edge, then activation)")

    print("\nWhere this differs from the paper:")
    print("  - Scale. The paper traces an 18-layer language model and Claude 3.5 Haiku with up to 30 million features trained"
          f" on billions of tokens. This is a 2-layer model, {xs.shape[1]} token positions and {N_LAYERS * N_FEATURES} features, so"
          " the reconstruction error is far lower and the scores far higher than the paper's. They are not comparable numbers.")
    print("  - Cross-layer against per-layer. The paper's main quantitative result is a much higher replacement score for"
          " cross-layer transcoders (0.61 against 0.37). With two layers a feature of layer 0 has one extra decoder and"
          " there are no long chains of amplification to collapse, so no such gap should be expected here: read the"
          " difference printed in [5] as it is.")
    print("  - The model had help. An extra training loss asks layer 0 to compute the middle entity where f is read, so"
          " that the circuit is known in advance. A language model gets no such loss.")
    print("  - Features are not all clean. The percentages in [6] show that some features mix several labels; the paper"
          " discusses the same problem for real features.")
    print("  - A layer-0 feature reads the stream before layer 0's MLP, where only x and f are present, so a feature at the"
          " f position that is selective for a middle entity is a detector of one or a few (x, f) pairs that lead to it,"
          " not an abstract concept of the entity; the pair counts in [7] show how many. Its decoder is what writes the"
          " middle entity.")
    print("  - Attention is frozen everywhere, as in the paper: nothing here explains why a position attends where it does.")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

