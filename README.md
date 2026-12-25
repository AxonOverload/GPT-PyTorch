# GPT-PyTorch 


A decoder-only Transformer implemented in PyTorch, exploring model architecture, autoregressive generation, and inference optimization.


##Implementations

- GPT Architecture ("gpt.py"): Transformer architecture and core components.

- KV Caching ("kv_caching.py"): Key-value caching for efficient autoregressive decoding, including prompt prefill and incremental generation.

- Sampling ("topk.py"): Temperature scaling and top-k sampling for token generation.