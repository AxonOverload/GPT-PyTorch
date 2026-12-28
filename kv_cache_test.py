import torch
from KV_Caching import model, vocab_size


model.eval()
idx = torch.randint(0,vocab_size,(1,10))
full,_ = model(idx)
_,caches = model.forward_cached(idx[:,:9],None,0)
last,_ = model.forward_cached(idx[:,9:],caches,9)
print((full[:,-1] - last[:,0]).abs().max())