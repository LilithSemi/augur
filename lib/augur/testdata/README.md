# Reference values for the layer kernels

`ops_ref.json` holds inputs and the expected outputs for each kernel, every float written as
a C99 hexadecimal float so no decimal rounding enters the fixture. Produced once with numpy
2.5.2 under Nix on 2026-09-28, computing each formula in fp32 throughout.

The formulas come from FreeToken's GLM-5.3-Flash implementation, which is the reference for
this model, not from a guess:

- **rmsnorm**: `x * rsqrt(mean(x * x) + eps) * w`
- **swiglu_clamp**: `min(gate, limit) * sigmoid(alpha * min(gate, limit)) * clamp(up, -limit, limit)`.
  The gate takes an UPPER clamp only while the up takes a symmetric one, the sigmoid sees the
  CLAMPED gate, and there is no `+ 1` on the up. That last part is what separates it from the
  gpt-oss SwiGLU-OAI variant, whose kernel is otherwise identical.
- **softmax**: the numerically stable form, subtracting the maximum first.
- **router**: the `noaux_tc` scheme. `scores = sigmoid(logits)`, selection uses
  `scores + e_score_correction_bias`, but the returned weights are gathered from the
  UNBIASED scores, then divided by their sum plus 1e-20 and scaled by
  `routed_scaling_factor`. Returning biased weights is the easy mistake here.

The router case uses 16 experts with a top-k of 4 and a scale of 2.5. `ids` are in ascending
order with `weights` permuted to match, so a comparison does not depend on tie ordering.

## How exactly to compare

IEEE 754 requires `sqrt` to be correctly rounded but does NOT require it of `exp`. So:

- **rmsnorm** compares EXACTLY. It only uses `sqrt`, which every conforming implementation
  rounds identically.
- **swiglu_clamp**, **softmax** and **router** compare within a few units in the last place,
  because each goes through `exp` and numpy's and Zig's differ there. Observed differences
  against this fixture were 1 and 2 ulp.

The tolerance is tight on purpose. An algorithmic mistake, such as clamping the gate
symmetrically or returning biased router weights, is wrong in the leading digits and still
fails. A test in `ops_test.zig` proves the tolerance rejects such an error rather than
absorbing everything.

# Reference values for the matrix vector product and the dense block

`ffn_ref.json`, produced the same way on 2026-09-28 with numpy 2.5.2 and `gguf-py` 9967.
A hidden width of 32 and a feed forward width of 64, because Q8_0 needs a row length that is
a multiple of 32.

- **gemv_f32**: a `[rows, cols]` row major weight times a vector of `cols`, all f32.
- **gemv_q8_0**: the same weight quantized to Q8_0 by `gguf-py`, with the expected output
  computed from the DEQUANTIZED values. The comparison therefore measures the matrix vector
  product and not the quantizer, which the fixtures in `augur-weights/testdata` already pin.
  `blocks` holds the raw block bytes as integers.
- **dense_ffn**: a whole leading dense block in the order the model runs it, with every
  intermediate kept so a failure says WHICH step is wrong rather than only that the end
  result is:
  `normed` after the rms norm, `gate` and `up` after their projections, `act` after the
  clamped SwiGLU, and `out` after the down projection.

These go through `exp`, so compare them the same way as `ops_ref.json`: within a few units in
the last place, not bit for bit. A matrix vector product also accumulates, so the tolerance
there scales with the reduction length rather than being a fixed small number.

# Reference values for the sparse mixture of experts block

`moe_ref.json`, produced the same way on 2026-09-28. Eight experts with a top-k of two, a
hidden width of 32, a feed forward width of 64, one shared expert, and a routed scaling
factor of 2.5.

Expert weights are STACKED, which is how a real checkpoint stores them: `w_gate_exps` is
`[experts, ffn, hidden]` row major, so expert `e` occupies rows `e * ffn` to `(e + 1) * ffn`
of a flat `[experts * ffn, hidden]` view. The real file agrees:
`blk.16.ffn_gate_exps.weight` is `[4096, 2048, 288]` in GGUF order, which reverses to
`[288, 2048, 4096]`.

The block runs as:

```
normed = rmsNorm(x, norm_w, eps)
logits = W_router @ normed
ids, weights = route(logits, bias)        the noaux_tc scheme
routed = sum over the chosen experts of weight * ffn(expert, normed)
out    = routed + ffn(shared, normed)
```

Every stage is recorded so a failure names the step: `normed`, `logits`, `ids`, `weights`,
`per_expert` with each chosen expert's own output, `routed` before the shared expert is
added, `shared`, and `out`.

The chosen weights sum to exactly the scaling factor, which is what normalising before
scaling means. A test should check that, because it catches the two orderings being swapped.

# Reference values for decode attention

`attn_ref.json`, produced the same way on 2026-09-28. Three cases, each with `q` as
`[n_heads, head_dim]`, `k` and `v` as `[seq, n_kv_heads, head_dim]`, and `out` as
`[n_heads, head_dim]`:

- **mha**: four heads, four key value heads, head dim 8, six cached positions.
- **gqa**: four query heads sharing two key value heads, so query head `h` reads key value
  head `h / (n_heads / n_kv_heads)`. Grouping is what a real model uses to shrink the cache.
- **seq1**: one cached position, the first decode step. Its probabilities are all exactly one
  and its output is exactly `v[0]`, which is a structural check that needs no fixture at all.

`probs` holds the attention weights after the softmax, so a failure says whether the scores
or the value-weighted sum is wrong.

Decode attends over the WHOLE cache with no causal mask, because the single query position is
the newest token and every cached position precedes it. A mask belongs to prefill, which
processes many query positions at once and is a separate job.

# Reference trace for a whole toy model

`model_ref.json`, produced the same way on 2026-09-28. A complete transformer small enough to
check by hand: vocabulary 16, hidden 8, feed forward 16, two layers, two query heads over one
key value head so the grouping is exercised, head dimension 4.

No rotary embedding and a plain SwiGLU, so the trace isolates the block structure rather than
the activation choices, which their own fixtures already pin.

One step is:

```
x = embed[token]
for each layer:
    h  = rmsNorm(x, attn_norm, eps)
    q  = Wq @ h ; k = Wk @ h ; v = Wv @ h
    append k and v to that layer's cache
    a  = decodeAttention(q, cache)
    x  = x + Wo @ a                        a residual, not a replacement
    h2 = rmsNorm(x, ffn_norm, eps)
    x  = x + Wdown @ swiglu(Wgate @ h2, Wup @ h2)
logits = lm_head @ rmsNorm(x, final_norm, eps)
```

`steps` records every step: the token fed in, the full logits, and the greedy choice. The
prompt is `[3, 7, 1]` and the whole run produces `[15, 2, 2, 1, 5, 14, 4]`.

Matching that token sequence is the real check. Each layer feeds the next and the cache grows
every step, so an error anywhere shows up as a different token. The per step logits are kept
so a failure says WHICH step diverged, and the residual additions are worth stating because
replacing rather than adding is an easy mistake that still produces plausible output.

# Reference values for the gated delta rule

`kda_ref.json`, produced the same way on 2026-09-28. Three heads of dimension 4 over five
decode steps, with the state carried between them, so a mistake in the recurrence compounds
rather than cancelling.

This is the mathematical heart of KDA, the linear attention that 34 of GLM-5.3-Flash's 46
layers use. The formulas come from FreeToken's kernels, not from a guess.

The gate is the SAFE form, which is what the target checkpoint declares by carrying
`kda.gate_lower_bound` of -5.0:

```
gate  = lower_bound * sigmoid(exp(A_log[head]) * (g_raw + dt_bias))   in (lower_bound, 0)
decay = exp(gate)                                                     in (0.0067, 1)
```

Per step, per head, with the state `S` shaped `[head_dim, head_dim]` as key by value:

```
q, k  = l2norm(q), l2norm(k)          with an epsilon of 1e-6 inside the square root
beta  = sigmoid(b_raw[head])
S    *= decay along the KEY axis       one decay per key channel, not one per head
d     = v - sum over keys of S * k     the delta correction
d    *= beta
S    += outer(k, d)                    a rank one update
out   = sum over keys of S * q
```

Each step records `q`, `k`, `v`, `g_raw`, `b_raw`, the resulting `out`, and the WHOLE state
afterwards, so a failure says whether the output or the carried state went wrong.

The decay applying along the key axis is the detail worth checking. Applying it along the
value axis instead still produces finite plausible numbers and still decays, so only a
reference catches it.

`kda_ref.json`, `kdalayer_ref.json` and `hybrid_ref.json` were rewritten on 2026-10-03 with
numpy 2.5.1 because their numbers held the value axis while this file described the key axis.
The text was right and the data was wrong: the generator and the documentation disagreed, and
the implementation was then changed to match the data, which cost a factor of six in
perplexity on the real checkpoint.

Each rewrite kept the recorded inputs and recomputed only the expected outputs. Every one was
first run with the value axis and checked to reproduce the file it replaced, to within 1e-6 on
each float and exactly on each integer, so the rewrite is known to change the axis and nothing
else. Note that the toy model in `hybrid_ref.json` moves by only about 0.08 in its logits and
not at all in its chosen tokens, so it is too small to settle the question on its own.

# Reference values for the whole KDA layer

`kdalayer_ref.json`, produced the same way on 2026-09-28. Hidden 16, two heads of dimension 4,
a convolution kernel of 3, over four decode steps with BOTH states carried: the recurrent
matrix and the convolution window.

The structure comes from FreeToken's `Glm5NextKDA`. One step is:

```
proj          = W_in @ x                 split into qkv (3 * H * D), b (H), f_a (D), g_a (D)
g1            = W_fb @ f_a               the forget gate logits, low rank, D up to H * D
g2            = W_gb @ g_a               the output gate logits, the same shape
qkv           = silu(depthwise_conv(qkv, conv_w, conv_state))
q, k, v       = split(qkv, three ways)
core          = the gated delta rule over q, k, v, g1, b
o[head]       = rmsNorm(core[head], o_norm_w, eps) * sigmoid(g2[head])
y             = W_o @ o
```

Details that are easy to get wrong and are all exercised here:

- The convolution is DEPTHWISE: each channel has its own kernel and channels never mix.
- It is CAUSAL over the last `kernel` positions, so the state holds the previous `kernel - 1`
  tokens and the new token is appended at the END of the window.
- SiLU is applied AFTER the convolution, not before.
- The forget and output gates are LOW RANK. `f_a` and `g_a` are only `head_dim` wide and are
  projected up to `heads * head_dim`, which is why the projection matrices are the shape they
  are.
- The output norm is applied PER HEAD over `head_dim`, gated by the matching slice of `g2`,
  and the norm comes BEFORE the gate.

Each step records `conv_out`, `core`, `o`, `y` and both states, so a failure names the stage.

# Reference values for the Nemo port

`nemo_gdp_ref.json`, `nemo_attn_ref.json`, `nemo_moe_ref.json`, `nemo_dense_ref.json` and
`nemo_resid_ref.json` come from numpy references of the vLLM fork source (exporter in
`export/` beside them, outside this repo), float32 throughout, every float a C99 hexadecimal float, seed 1234, four tokens.
`nemo_params.json` is a verbatim copy of the checkpoint `params.json`.

Each file lists the shape of every array under `shapes`. Each has a small synthetic case at the
top level (reduced dimensions, random weights) with every named intermediate, and a `real`
section with real checkpoint tensors sliced to fit. The `meta` string in each file explains the
order of operations and exactly what was sliced. Infinity is written as `"-inf"`.
