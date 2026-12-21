# Time encoding in DynGraphEval: a step-by-step guide

This guide explains the cosine time encoder used by TGN, TGAT, and GraphMixer in this repository. It starts with one event and builds toward the implementation, model architecture, and research interpretation.

> **The central idea:** the encoder turns one elapsed-time number into a list of cosine values measured at different speeds. The model receives that list as features. The encoder does not automatically make old events less important.

The canonical implementations are `models/tgn/tpnet_components.py:TimeEncoder` and `src/TGB_TPNet/models/modules.py:TimeEncoder`.

---

## 1. Begin with one prediction

Suppose we want to predict a link at query time `17`.

Two earlier events are available:

| Event | Event time | Elapsed time at query |
|---|---:|---:|
| A | 12 | `17 - 12 = 5` |
| B | 16 | `17 - 16 = 1` |

Event B is more recent because its elapsed time is smaller.

We write elapsed time as:

\[
\Delta = t - t_i
\]

where:

- \(t\) is the query time;
- \(t_i\) is the earlier event time;
- \(\Delta\), pronounced “delta,” is the event's age at the query.

The time encoder normally sees `5` and `1`. It does **not** see the absolute event times `12` and `16`.

### Why use elapsed time?

Elapsed time answers a useful question directly:

> How long ago did this event happen relative to the prediction being made?

It also has a useful invariance. If every timestamp increases by the same constant, the elapsed time is unchanged:

\[
(17+100)-(12+100)=17-12=5.
\]

This also means elapsed time alone cannot identify hour of day, day of week, or season. Those require separate calendar features.

### Units come from the dataset

If timestamps are seconds, then \(\Delta=5\) means five seconds. If timestamps are days, it means five days. The formula itself does not identify the unit.

For `tgbl-wiki` v2, the unit is verified as **relative elapsed seconds from the observation start**. The official archive spans `0..2,678,373`; TGB describes the dataset as covering one month, and py-tgb copies the raw timestamp column without rescaling. The span is `2,678,373 / 86,400 = 30.9996875` days. This conclusion is dataset-specific and must not be transferred to other TGB datasets without separate evidence.

---

## 2. Why not give the model only the number 5?

We could pass the scalar `5` directly to a neural network. Instead, this implementation converts it into a vector such as:

```text
5  →  [0.284, 0.878, 0.999, ...]
```

Each position responds to elapsed time at a different speed. A useful analogy is a bank of clock hands:

- a fast hand changes substantially over short intervals;
- a medium hand changes over medium intervals;
- a slow hand changes only over long intervals.

Seeing all the hands gives the model a multiscale description of the same age.

This vector is only a **representation**. It is not:

- a decay function;
- a recency score;
- proof that the model uses time;
- proof that older events receive less attention.

The downstream network learns whether and how to use it.

---

## 3. Build one encoded feature step by step

One coordinate of the encoder is:

\[
\phi_j(\Delta)=\cos(\omega_j\Delta+b_j).
\]

Do not read the full expression all at once. For one elapsed time and one coordinate, the code performs three small operations.

### Step 1: multiply by a weight

\[
z_j=\omega_j\Delta
\]

The weight \(\omega_j\), pronounced “omega j,” controls how quickly this coordinate changes as elapsed time changes.

### Step 2: add a bias

\[
a_j=z_j+b_j
\]

The bias \(b_j\) shifts the cosine wave. It is often called a phase shift.

### Step 3: apply cosine

\[
\phi_j(\Delta)=\cos(a_j)
\]

The result is always between `-1` and `1`.

### Numerical example

Use an illustrative weight \(\omega=0.1\), bias \(b=0\), and age \(\Delta=5\):

1. Multiply: \(0.1\times5=0.5\).
2. Add the bias: \(0.5+0=0.5\).
3. Apply cosine: \(\cos(0.5)\approx0.878\).

So this one coordinate maps age `5` to approximately `0.878`.

---

## 4. From one feature to a vector of features

The encoder repeats the same three operations with many different weights and biases.

For a two-feature illustration:

\[
\omega=(1,0.1),\qquad b=(0,0).
\]

For the event of age \(5\):

| Coordinate | Multiply | Cosine output |
|---|---:|---:|
| Fast: \(\omega_0=1\) | \(1\times5=5\) | \(\cos(5)\approx0.284\) |
| Slow: \(\omega_1=0.1\) | \(0.1\times5=0.5\) | \(\cos(0.5)\approx0.878\) |

The encoded vector is therefore:

\[
\boldsymbol{\phi}(5)\approx(0.284,0.878).
\]

For the more recent event of age \(1\):

\[
\boldsymbol{\phi}(1)=(\cos(1),\cos(0.1))\approx(0.540,0.995).
\]

In this particular example the more recent event has larger values. That is not a general rule. Cosine rises and falls repeatedly, so a larger feature value does not mean “more recent.”

### Tensor shapes

The training default is `d = 100` features per age.

If an input tensor contains:

- `B = 2` examples;
- `L = 3` elapsed times per example;

then its shape is `[2, 3]`. The encoder produces 100 features for each scalar, so the output shape is `[2, 3, 100]`.

```text
input:   2 examples × 3 ages
output:  2 examples × 3 ages × 100 time features
```

The `unsqueeze(2)` in the implementation adds the final size-one axis needed by the linear layer. It does not alter the elapsed-time values.

---

## 5. What the code initializes

The implementation is:

```python
self.w = nn.Linear(1, time_dim)
self.w.weight = nn.Parameter(
    (torch.from_numpy(1 / 10 ** np.linspace(0, 9, time_dim,
                                           dtype=np.float32)))
    .reshape(time_dim, 1)
)
self.w.bias = nn.Parameter(torch.zeros(time_dim))

# forward
return torch.cos(self.w(timestamps.unsqueeze(2)))
```

For the usual case \(d>1\), coordinate \(j\) starts with:

\[
\omega_j^{(0)}=10^{-9j/(d-1)},\qquad b_j^{(0)}=0.
\]

Here is what that means in plain language:

1. The first weight is `1`.
2. The final weight is `0.000000001`, or \(10^{-9}\).
3. The weights between them are evenly spaced on a logarithmic scale.
4. Every bias begins at zero.
5. At age zero, every feature begins at \(\cos(0)=1\).

For a small four-feature illustration, the initialized weights are:

```text
[1, 0.001, 0.000001, 0.000000001]
```

The real default uses 100 more closely spaced values over the same range.

### Frequency versus period

A weight controls angular frequency. One cosine cycle takes:

\[
P=\frac{2\pi}{|\omega|}
\]

input units.

For example:

| Weight \(\omega\) | Period \(P\) | Interpretation |
|---:|---:|---|
| `1` | about `6.28` units | changes quickly |
| `0.1` | about `62.8` units | changes more slowly |
| `0.001` | about `6,283` units | changes very slowly |

The period is not \(1/\omega\), because cosine uses radians and a full cycle is \(2\pi\) radians.

### Trainable and fixed versions

The encoder contains `d` weights and `d` biases, for `2d` scalar parameters.

- In TGN and TGAT, training can update both weights and biases.
- In GraphMixer, this encoder is fixed at initialization.
- In FixedEnc interventions, both weights and biases have gradients disabled.

A fixed encoder still produces different features for different ages. “Fixed” does not mean “no time.”

---

## 6. Why cosine can help—and what it cannot guarantee

### Bounded values

Every feature stays between `-1` and `1`. This avoids passing a potentially very large raw timestamp directly downstream.

### Multiple scales

Fast and slow coordinates let downstream layers combine information across short and long intervals.

### Smooth changes

A small change in elapsed time normally produces a small change in a cosine feature. This can make gradual temporal patterns easier to learn.

### But cosine repeats

Cosine is periodic:

\[
\cos(0)=1,\qquad \cos(2\pi)=1,\qquad \cos(4\pi)=1.
\]

One coordinate therefore maps multiple ages to the same value. Combining many frequencies can reduce ambiguity over a finite observed range, but it does not guarantee a globally unique encoding.

### Cosine is not monotonic decay

A larger age does not force a smaller feature. If the scientific hypothesis specifically requires influence to decrease with age, a function such as

\[
g(\Delta)=\exp(-\lambda\Delta),\qquad \lambda\geq0,
\]

expresses that assumption more directly.

---

## 7. Follow one time feature through each model

The three models start with the same basic encoder but use its output differently.

### TGAT: time features help compare historical neighbors

For a query at time \(t\):

1. The query node receives \(\boldsymbol{\phi}(0)\).
2. A historical neighbor seen at \(t_i\) receives \(\boldsymbol{\phi}(t-t_i)\).
3. The neighbor's node state, edge features, and time features are concatenated.
4. Learned attention layers compare the query with each historical neighbor.
5. A weighted combination becomes the new representation.

```text
historical time ti
       │
       ▼
age Δ = t - ti
       │
       ▼
cosine time vector φ(Δ)
       │
       ├── node features
       ├── edge features
       ▼
learned attention
       ▼
neighbor contribution
```

The encoder does not directly choose an attention weight. Learned matrices and the other features decide how age affects attention.

TGAT has no persistent node-memory bank, but it still uses causal historical lookup and the default `recent` neighbor sampler. Those remain temporal signals even if the explicit encoder is zeroed.

### TGN: the same encoder is used in two places

TGN has two distinct elapsed-time questions.

#### Path A: historical-neighbor age

As in TGAT, attention uses:

\[
\Delta_i=t-t_i.
\]

This asks: **How old is this historical interaction at the query?**

#### Path B: node-memory age

If node \(u\)'s memory was last updated at \(\tau_u\), a new memory message includes:

\[
\boldsymbol{\phi}(t-\tau_u).
\]

This asks: **How long has this node's stored state gone without an update?**

These ages can differ. At query time `17`, a sampled neighbor from time `12` has age `5`, while a node last updated at time `9` has memory age `8`.

Zeroing TGN's shared encoder affects both paths. Freezing preserves both paths but prevents their weights and biases from adapting. TGN's memory-update sequence and historical-neighbor selection remain temporal in either case.

### GraphMixer: fixed time features enter a trainable mixer

GraphMixer:

1. computes \(\boldsymbol{\phi}(t-t_i)\) with fixed encoder parameters;
2. concatenates it with edge features;
3. masks padded positions;
4. feeds the result into trainable projection and MLP-Mixer layers.

Its separate historical node-feature branch does not receive these time features.

“Fixed time encoder” therefore means only that the cosine weights and biases do not train. The rest of GraphMixer still learns.

---

## 8. Other temporal information does not disappear with NoEnc

Time encoding is only one temporal channel.

| Temporal channel | What it contributes | Present after zeroing the encoder? |
|---|---|---:|
| Causal cutoff | Only strictly earlier events may be used | Yes |
| Recent-neighbor sampling | Prefers the latest available historical events | Yes |
| Event order | Preserves interaction sequence | Yes |
| TGN memory | Carries state through prior interactions | Yes |
| Edge and node features | May correlate with temporal behavior | Yes |
| Explicit cosine features | Represents numerical elapsed time | **No** |

Therefore, NoEnc means “remove explicit cosine outputs,” not “remove all time from the model.”

---

## 9. Understand the repository's interventions

### Learned cosine: baseline TGN and TGAT

The encoder starts with geometrically spaced weights, then training may change its weights and biases.

### FixedEnc

`models/tgn_fixed_enc/` and `models/tgat_fixed_enc/` disable gradients for both encoder weights and biases.

What changes:

- encoder parameters cannot adapt.

What remains:

- nonconstant cosine time features;
- trainable downstream layers;
- temporal neighbor sampling;
- TGN memory.

### Constant-input

`models/tgn_constant_input/`, `models/tgat_constant_input/`, and `models/graphmixer_constant_input/` replace the age-dependent output with the explicitly learnable constant vector `1 + b`, where `b` is the existing time-encoder bias. It starts at the baseline value `φ(0) = 1` and has unit gradient with respect to `b`. The frequency weights remain present but inactive because age variation is removed. We do not use `cos(b)`: at the zero initialization its derivative is zero, which would accidentally freeze the condition at all ones. For GraphMixer, the normally fixed bias is explicitly trainable in this condition. This separates variation with elapsed time from the availability of a learned constant feature vector without adding parameters.

### NoEnc

`models/tgn_no_enc/`, `models/tgat_no_enc/`, and `models/graphmixer_no_enc/` replace the encoder output with zeros of the same shape, dtype, and device.

What changes:

- downstream layers receive no numerical elapsed-time feature from this encoder.

What remains:

- causal history;
- event order;
- recent-neighbor sampling;
- TGN memory and its update order.

Historical NoEnc result files are invalid because the intervention was not preserved correctly during old training/evaluation paths. They remain quarantined in `evidence/results/registry.json`. Only newly trained checkpoints with complete provenance may be used.

### Continuous time scaling

The `*_time_{hour,day,week,month}` variants multiply the encoder input by a scale \(s\):

\[
\Delta\longrightarrow s\Delta.
\]

The resulting feature is:

\[
\phi_j(s\Delta)=\cos(\omega_j s\Delta+b_j).
\]

For a fixed encoder this changes the effective period. For a trainable encoder, training could theoretically compensate by changing \(\omega_j\), although optimization is not guaranteed to do so.

Scaling by `1/86400` does **not** round events into days. Sub-day differences remain continuous.

### Discrete binning

Binning is a different intervention:

\[
\Delta\longrightarrow \left\lfloor\frac{\Delta}{W}\right\rfloor.
\]

With width \(W\), all ages in the same interval receive the same integer bin. Unlike continuous scaling, this intentionally discards within-bin differences.

Do not describe scaling and binning as the same experiment.

---

## 10. A simple scaling example

Assume only for this example that timestamps are seconds.

Take:

- age \(\Delta=3600\) seconds;
- weight \(\omega=1\);
- bias \(b=0\).

Without scaling, cosine receives an angle of `3600` radians:

\[
\cos(1\times3600).
\]

With hour scaling \(s=1/3600\), cosine receives an angle of `1` radian:

\[
\cos\left(1\times\frac{3600}{3600}\right)=\cos(1).
\]

This changes how quickly the initialized feature oscillates over the observed data. It does not alter event order, neighbor selection, or the underlying timestamps.

---

## 11. How to interpret evaluation metrics

### Standard MRR

Standard MRR uses the TGB-provided negative candidates.

### Frozen Recency MRR

Frozen Recency uses candidate history available through training and validation. Test events do not expand the candidate history.

### Online Recency MRR

Online Recency additionally incorporates strictly earlier test timestamp groups. The current timestamp group remains invisible until every event in that group has been scored.

### Matched-positive Standard MRR

The evaluation also reports Standard MRR restricted to positives eligible under each Recency policy. This aligns which positives are included, but it does not make Standard and Recency candidate distributions equivalent.

A high Recency MRR does not by itself prove that the cosine encoder learned elapsed time. It may also reflect:

- candidate-set composition;
- repeated destinations;
- temporal neighbor sampling;
- memory;
- node or edge features.

---

## 12. What the historical results do and do not establish

The repository preserves exploratory results under `evidence/results/`. Their validity classifications are in `evidence/results/registry.json`.

Some old NoEnc, TGAT FixedEnc, and continuous-scaling results are classified invalid because their interventions were missing or applied only during evaluation. They must not support scientific claims.

The valid exploratory evidence is still insufficient to conclude that:

- time encoding is useless;
- trained frequencies represent recency;
- memory explains all performance;
- one time scale is optimal;
- behavior generalizes beyond one dataset and seed.

Those conclusions require matched training, multiple actual seeds, intervention parity, complete coverage, checkpoint provenance, and uncertainty estimates.

---

## 13. Optional deeper math

You can understand the implementation without this section. It is included for mechanism analysis.

### How output changes with age

For

\[
\phi_j(\Delta)=\cos(\omega_j\Delta+b_j),
\]

the derivative with respect to age is:

\[
\frac{\partial\phi_j}{\partial\Delta}
=-\omega_j\sin(\omega_j\Delta+b_j).
\]

This says:

- larger \(|\omega_j|\) can make a coordinate change faster;
- the rate also depends on the current phase;
- at initialization, with \(b_j=0\), the age derivative is zero exactly at \(\Delta=0\).

Near zero phase:

\[
\cos(\omega_j\Delta)\approx1-\frac{(\omega_j\Delta)^2}{2}.
\]

So a slow coordinate can be nearly constant over short gaps.

### How training changes weights and biases

The parameter derivatives are:

\[
\frac{\partial\phi_j}{\partial\omega_j}
=-\Delta\sin(\omega_j\Delta+b_j),
\]

\[
\frac{\partial\phi_j}{\partial b_j}
=-\sin(\omega_j\Delta+b_j).
\]

The downstream loss supplies another multiplier through backpropagation. Large elapsed times can therefore produce large or highly oscillatory frequency gradients. This is one reason input units and numerical scale matter.

### Why cosine-only is not the usual shift-invariant Fourier pair

At zero bias, the inner product between two encoded ages contains:

\[
\cos(\omega\Delta)\cos(\omega\Delta')
=\frac{1}{2}\left[
\cos(\omega(\Delta-\Delta'))+
\cos(\omega(\Delta+\Delta'))
\right].
\]

The second term depends on the sum of the ages. Paired sine and cosine features instead satisfy:

\[
\cos(\omega\Delta)\cos(\omega\Delta')+
\sin(\omega\Delta)\sin(\omega\Delta')
=\cos(\omega(\Delta-\Delta')).
\]

This repository uses cosine-only features as inputs to learned layers, not as a prescribed kernel.

---

## 14. Common misunderstandings

### “A larger cosine value means a more recent event.”

No. Cosine repeats and is not monotonic.

### “FixedEnc removes time.”

No. It preserves a changing function of elapsed time but prevents encoder parameters from training.

### “NoEnc removes all temporal information.”

No. Causal history, order, recent sampling, and TGN memory remain.

### “Dividing seconds by 86,400 creates daily bins.”

No. It changes units continuously. Binning requires an operation such as `floor(Δ / W)`.

### “If MRR does not change, timestamps are irrelevant.”

No. The result is conditional on the architecture, dataset, candidate task, intervention correctness, and other remaining temporal channels.

### “TGN, TGAT, and GraphMixer isolate learned versus fixed encoding.”

No. They differ in memory and aggregation as well as encoder behavior. Use within-architecture interventions for causal comparisons.

---

## 15. Code map

- `models/tgn/tpnet_components.py`: encoder, attention, neighbor sampling, and both TGN time paths.
- `models/tgat/tgat_components.py`: TGAT construction using the shared encoder.
- `models/graphmixer/graphmixer_components.py`: fixed encoder and mixer input path.
- `models/*_fixed_enc/patches/train_link_prediction.py`: fixed-parameter interventions.
- `models/*_no_enc/patches/train_link_prediction.py`: zero-output interventions.
- `models/*_time_scale/patches/train_link_prediction.py`: continuous scaling interventions.
- `hpc/eval.py`: evaluation-time intervention restoration and metric generation.
- `evaluate/negative_sampler.py`: frozen and online Recency candidate construction.
- `docs/EXPERIMENT_PROTOCOL.md`: causal history and reporting requirements.
- `evidence/results/registry.json`: historical artifact validity classifications.

### Related but different encoders

- `models/tpnet/tpnet_components.py` applies `log(Δ + 1)` before a fixed cosine encoder.
- `models/components.py` contains a separate PyG-style encoder with default linear-layer initialization.
- `src/TGB_TPNet/models/NAT.py:TimeEncode` is another implementation.

Do not transfer claims between these classes without checking the exact model and checkpoint.

---

## 16. Further reading

- Xu et al., **Inductive Representation Learning on Temporal Graphs** (TGAT, ICLR 2020).
- Rossi et al., **Temporal Graph Networks for Deep Learning on Dynamic Graphs** (2020).
- Cong et al., **Do We Really Need Complicated Model Architectures for Temporal Networks?** (GraphMixer, ICLR 2023).

When comparing the papers with this project, use the behavior of the exact implementation rather than assuming every class follows the paper identically.
