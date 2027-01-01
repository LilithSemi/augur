# Quantization fixtures

Real quantized blocks cut from a published checkpoint, with the expected f32 output from an
independent decoder. The hand-built tests beside each dequantizer agree with a wrong reading
of a format. These do not, because nothing here came from the Zig code.

Source: `marcorez8/GLM-5.3-Flash-Abliterated-Heretic-V2-UD-IQ4_XS` on HuggingFace, fetched
2026-09-27. The bytes are in `../fixture_blocks.zig`. Each array holds the first one or two
blocks of the named tensor, taken by HTTP
range request at the byte offset the GGUF tensor table gives.

| Name | Shard | Tensor | Byte offset | Bytes | Values |
|---|---|---|---|---|---|
| `f32` | 2 | `output_norm.weight` | 520427040 | 256 | 64 |
| `q8_0` | 2 | `token_embd.weight` | 520443424 | 68 | 64 |
| `q6_k` | 2 | `output.weight` | 30240 | 420 | 512 |
| `iq4_xs` | 2 | `blk.3.ffn_down_exps.weight` | 2243151520 | 272 | 512 |
| `iq3_s` | 2 | `blk.3.ffn_gate_exps.weight` | 3535521440 | 220 | 512 |
| `q4_k` | 5 | `blk.45.ffn_down_exps.weight` | 4219156096 | 288 | 512 |
| `q3_k` | 5 | `blk.45.ffn_gate_exps.weight` | 5587023488 | 220 | 512 |

Each `.expected` holds one value per line as a C99 hexadecimal float, so no decimal rounding
enters the fixture. They were produced once with `gguf.quants.dequantize` from `gguf-py`
9967 and numpy 2.5.2, run under Nix. That decoder shares no code with Augur, which is the
whole value of these files.

To regenerate, read the tensor table of a shard, compute `data_offset + tensor offset`, fetch
that range, and run the blocks through `gguf.quants.dequantize`. Do not regenerate from
Augur's own output.

## Planar fixtures

A safetensors checkpoint keeps the quantized values and their block scales in two separate
tensors, so these fixtures come in three parts: the values and the `_scale` array in
`../fixture_blocks.zig`, and `.expected` for the result.

Source: DeepSeek-V4-Flash-0731, shard 2, read 2026-09-28. The
expectations come from `ml_dtypes` 0.6.0 and numpy 2.5.2, using its native
`float8_e4m3fn` and `float4_e2m1fn` types. That decoder shares no code with Augur.

| Name | Tensor | Layout |
|---|---|---|
| `f8_e4m3_planar` | `layers.0.attn.wkv.weight` and `.scale` | 256 values of row 0 of a `[512, 4096]` tensor, 128 by 128 block scales |
| `fp4x2_planar` | `layers.0.ffn.experts.0.w1.weight` and `.scale` | 64 values of a `[2048, 2048]` byte tensor whose logical shape is `[2048, 4096]`, one scale per 32 elements |

The expert weights are MXFP4: fp4 packed two per byte with one E8M0 scale per 32 elements.
The `[2048, 128]` scale shape against a `[2048, 4096]` logical shape is what proves it.

