# GPT-PyTorch 


A decoder-only Transformer implemented in PyTorch, exploring model architecture, autoregressive generation, and inference optimization.


## Implementations

- GPT Architecture [`GPT.py`](GPT.py): Transformer architecture and core components.

- KV Caching [`KV_Caching.py`](KV_Caching.py): Key-value caching for efficient autoregressive decoding, including prompt prefill and incremental generation.

- KV Cache Test [`kv_cache-test.py`](kv_cache-test.py): Verification script checking numerical equivalence between cached prefill/decode outputs and a full uncached forward pass.

- Sampling [`Top_k.py`](Top_k.py): Temperature scaling and top-k sampling for token generation.

- LoRA Fine-Tuning [`LoRA.py`](LoRA.py): Low-Rank Adaptation (`LoRALinear`) wrapping frozen FFN linear layers (`r=4`, `alpha=8`) with zero-init, validation loss, weight delta, and base-weight invariance checks on `gpt_shakespeare.pt`.
