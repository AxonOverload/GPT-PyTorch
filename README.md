# GPT-PyTorch 


A decoder-only Transformer implemented in PyTorch, exploring model architecture, autoregressive generation, and inference optimization.


## Implementations

- GPT Architecture [`GPT.py`](GPT.py): Transformer architecture and core components.

- KV Caching [`Kv_Caching.py`](Kv_Caching.py): Key-value caching for efficient autoregressive decoding, including prompt prefill and incremental generation.

- Sampling [`Top_K.py`](Top_K.py): Temperature scaling and top-k sampling for token generation.
