import torch 
import torch.nn as nn
import torch.nn.functional as F
import urllib.request

url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
urllib.request.urlretrieve(url, 'input.txt')
text = open('input.txt', encoding='utf-8').read()

chars = sorted(set(text))
vocab_size = len(chars)

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}

encoder = lambda s : [stoi[c] for c in s]
decoder = lambda ids : "".join([itos[i] for i in ids])

data = torch.tensor(encoder(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


batch_size = 32
block_size = 64
d_model = 128
n_heads = 4
head_size = d_model // n_heads
n_layers = 4
dropout = 0.2


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y





class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(d_model, head_size, bias=False)
        self.query = nn.Linear(d_model, head_size, bias=False)
        self.value = nn.Linear(d_model, head_size, bias=False)
        self.register_buffer('mask', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)


    def forward(self, x, cache=None):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        if cache is not None:
            k = torch.cat([cache[0],k],dim=1)
            v = torch.cat([cache[1],v], dim=1)

        wei = q @ k.transpose(-2,-1) / (k.shape[-1]**0.5)

        if cache is None:
           wei = wei.masked_fill(self.mask[:T,:T]==0, float('-inf'))

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        return wei @ v, (k,v)



class MultiHead(nn.Module):
    def __init__(self,n_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_heads)])
        self.proj = nn.Linear(d_model,d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self,x,cache=None):
         outs, new_cache = [], []
         for i, h in enumerate(self.heads):
             o,kv = h(x,None if cache is None else cache[i])
             outs.append(o)
             new_cache.append(kv)

         concat = torch.cat(outs, dim=-1)
         return self.dropout(self.proj(concat)), new_cache


        
class FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Linear(4*d_model,d_model),
            nn.Dropout(dropout)
            )
        
    def forward(self,x):
        return self.net(x)




class Block(nn.Module):
    def __init__(self,n_heads):
        super().__init__()

        self.sa = MultiHead(n_heads,head_size)
        self.ffn = FFN()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)


    def forward(self,x,cache=None):
        a, new_cache = self.sa(self.ln1(x),cache)
        o = x + a
        out = o + self.ffn(self.ln2(o))
        return out, new_cache




class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size,d_model)
        self.blocks = nn.ModuleList([Block(n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.final = nn.Linear(d_model,vocab_size)


    def forward(self,idx,targets):
        B,T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))
        for block in self.blocks:
            x, _= block(x)
        x = self.ln_f(x)
        logits = self.final(x)
        loss = None
        loss = F.cross_entropy(logits.view(B*T,-1),targets.view(B*T))
        return logits, loss


    def forward_cached(self,idx,caches,start_pos):
        B,T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(start_pos, T+start_pos))
        new_caches=[]
        for i,block in enumerate(self.blocks):
            x,c = block(x,None if caches is None else caches[i] )
            new_caches.append(c)
        x = self.ln_f(x)
        logits = self.final(x)
        return logits, new_caches


    @torch.no_grad()   
    def generate_cache(self,idx,max_new_tokens,temp=0.5,top_k=10):
        logits, caches = self.forward_cached(idx,None,0)
        for _ in range(max_new_tokens):
            l = logits[:,-1,:]/temp
            v, _ = torch.topk(l,top_k)
            l[l<v[:,[-1]]] = float('-inf')
            probs = F.softmax(l,dim=-1)
            idx_next = torch.multinomial(probs,num_samples=1)
            idx = torch.cat([idx,idx_next],dim=1)
            logits, caches = self.forward_cached(idx_next,caches,idx.shape[1]-1)
        return idx



model = GPT()

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


@torch.no_grad()
def estimate_loss(iter=50):
    model.eval()
    out = {}
    
    for split in ['train','val']:
        losses = torch.zeros(iter)
        for i in range(iter):
         xb,yb = get_batch(split)
         _,loss = model(xb,yb)
         losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


for step in range(2000):

    if step % 250 == 0:
        r = estimate_loss()
        print(f'step:{step},train:{r['train']},val:{r['val']}')

    x,y = get_batch('train')
    logits, loss = model(x,y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
   





model.eval()
start = torch.zeros((1,1), dtype=torch.long)
out = model.generate_cache(start, max_new_tokens=60,temp=0.5,top_k=10)
print(decoder(out[0].tolist()))
