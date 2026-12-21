# Model Optimizer

One place for the speed and precision settings of Anima and MOSS-Image in ComfyUI:

- **compile**: `torch.compile` per DiT block (inductor). The first sample compiles, later ones
  run faster. Without a C++ compiler (MSVC `cl.exe` on Windows) the blocks stay eager.
- **fa2_fp16**: the blocks' attention on the RTX 50-series FlashAttention build (sm_120,
  `flash_attn_f16in_func`) with anima_lora's per-block QKᵀ accumulation. Without that build
  it does nothing.

The fp32 residual stream is always on: the stream, modulation, norms, embedders and head run
in fp32 around the block GEMMs (bf16, INT8 or fp8). A seed renders differently from a bf16
stream. It needs ComfyUI's own MOSS-Image model; the moss-image node's DiT keeps its own.

The model is detected from its DiT. Any other DiT with a block list gets the per-block compile
only.

## Nodes

| Node | In | Out | Use |
|---|---|---|---|
| Load Diffusion Model (Model Optimizer) | a file in `models/diffusion_models/`, weight dtype | MODEL | in place of Load Diffusion Model |
| Model Optimizer | MODEL | MODEL | after any loader and the LoRA / adapter nodes, before the sampler |

Both apply them in one order: stream, FA2, then compile.

On Anima, an INT8 file's block linears get an fp32 input to their int8 kernels
(comfy-kitchen#289), as Anima INT8 Loader does.

## Other nodes with the same settings

The Anima Adapter Loader (`stream`, `fa2_fp16`), Anima Block Compile, the MOSS-Image Loader
(`stream`, `fa2_fp16`), MOSS-Image fp32 Stream / FA2 fp16 and KSampler (Spectrum for MOSS)
(`compile`) keep theirs. Running both is harmless: the stream patch shares its keys with
theirs, so a second one replaces the first; a second FA2 override takes the calls first and
passes the rest to the one before it; a second compile replaces the first.

## Sources

`anima_stream.py` and `anima_fa2.py` are copies of ComfyUI-Anima_lora-Adapter 3.17.0;
`moss_stream.py` and `moss_fa2.py` of ComfyUI-MOSS-Toolkit 0.17.1; `block_compile.py` takes
the Anima path from ComfyUI-Anima-BlockCompile 0.1.0 and the MOSS path from
ComfyUI-Spectrum-KSampler 2.15.0.
