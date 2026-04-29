# Qwen3.6 DFlash on 2x RTX 2080 Ti 22GB

This fork contains a safety patch for Qwen3.6 DFlash speculative decoding on a dual RTX 2080 Ti 22GB NVLink host.

## Hardware Tested

- GPU: 2x NVIDIA GeForce RTX 2080 Ti 22GB
- Interconnect: NVLink
- CUDA architecture: sm_75
- Target model: `unsloth/Qwen3.6-27B-GGUF` / `Qwen3.6-27B-Q4_K_M.gguf`
- DFlash drafter: `spiritbuun/Qwen3.6-27B-DFlash-GGUF` / `dflash-draft-3.6-q8_0.gguf`

NVLink does not create a single 44GB unified-memory device. Use llama.cpp split mode and tensor split parameters.

## Patch Rationale

On this host, Qwen3.6 DFlash with `--split-mode layer --tensor-split 1,1` could trigger an illegal CUDA memory access after the first speculative cycle:

```text
CUDA error: an illegal memory access was encountered
ggml_backend_cuda_event_wait
```

This was not an OOM. The crash came from DFlash GPU tape replay building a single-backend graph while recurrent state tensors were split across CUDA backends by multi-GPU layer pipeline parallelism.

The patch keeps multi-GPU target offload enabled, but makes two safety changes:

- Disable pipeline event chaining for the DFlash draft model.
- Use CPU DFlash tape capture/replay automatically when layer pipeline parallelism spans more than one GPU backend.

Set `LLAMA_DFLASH_CPU_TAPE_REPLAY=0` to force the old GPU tape path for experiments. Leave it unset for the tested safe behavior.

## Stable DFlash Command

```bash
./build/bin/llama-server \
  -m /models/Qwen3.6-27B-Q4_K_M.gguf \
  -md /models/dflash-draft-3.6-q8_0.gguf \
  --spec-type dflash \
  -ngl 99 \
  -ngld 99 \
  --split-mode layer \
  --tensor-split 1,1 \
  -np 1 \
  -c 262144 \
  -cd 256 \
  -fa on \
  -b 256 \
  -ub 128 \
  --host 0.0.0.0 \
  --port 8080 \
  --jinja \
  --reasoning off \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --checkpoint-every-n-tokens -1
```

This profile was tested as stable on 2x RTX 2080 Ti 22GB with Qwen3.6-27B target plus Q8_0 DFlash drafter.

## Throughput Notes

For short deterministic prompts, DFlash can be fast when acceptance is high. For long prose generation, DFlash acceptance was low on this hardware and workload, so main-only inference was faster.

Best verified long-generation profile on the same host:

```bash
./build/bin/llama-server \
  -m /models/Qwen3.6-27B-Q4_K_M.gguf \
  --spec-type none \
  -ngl 99 \
  --split-mode layer \
  --tensor-split 1,1 \
  -np 1 \
  -c 262144 \
  -n 1024 \
  -fa on \
  -b 256 \
  -ub 128 \
  --host 0.0.0.0 \
  --port 8080 \
  --jinja \
  --reasoning off \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --checkpoint-every-n-tokens -1
```

Measured 768-token technical-note generation:

| Profile | Throughput | Notes |
| --- | ---: | --- |
| Default DFlash | 6.75 tok/s | 9.6% draft acceptance |
| DFlash `--draft 8 --draft-p-min 0.85` | 7.05 tok/s | 18.4% draft acceptance |
| Main-only `--spec-type none` | 26.52 tok/s | recommended for low-acceptance long prose |

Rejected no-precision-loss tuning attempts:

| Profile | Throughput | Decision |
| --- | ---: | --- |
| `--spec-type none -b 512 -ub 256` | 25.18 tok/s | slower |
| `--spec-type none -c 131072 -b 256 -ub 128` | 23.82 tok/s | slower |
| `--spec-type none -c 131072 --split-mode row` | 20.78 tok/s | slower |
| `--spec-type none --tensor-split 1.2,1` | 22.57 tok/s | slower |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` with main-only profile | 21.69 tok/s | slower |

## Client Stop Behavior

For OpenAI-compatible clients, always send an explicit token budget and stop list:

```json
{
  "max_tokens": 256,
  "stop": ["<|im_end|>", "<|endoftext|>"],
  "stream": true
}
```

If `stream` is `false`, long requests do not return until the full generation finishes.
