# GPT-PyTorch 


A decoder-only Transformer implemented in PyTorch, exploring model architecture, autoregressive generation, and inference optimization.


## Implementations

- GPT Architecture [`GPT.py`](GPT.py): Transformer architecture and core components.

- KV Caching [`KV_Caching.py`](KV_Caching.py): Key-value caching for efficient autoregressive decoding, including prompt prefill and incremental generation.

- Sampling [`Top_k.py`](Top_k.py): Temperature scaling and top-k sampling for token generation.
