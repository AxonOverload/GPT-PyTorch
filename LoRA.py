import torch
import torch.nn as nn
from GPT import GPT, vocab_size, get_batch

model = GPT()
model.load_state_dict(torch.load("gpt_shakespeare.pt", weights_only=True))


class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def add_lora_ffn(model, r=4, alpha=8):
    for p in model.parameters():
        p.requires_grad = False
    for block in model.blocks:
        net = block.ffn.net
        net[0] = LoRALinear(net[0], r, alpha)
        net[2] = LoRALinear(net[2], r, alpha)


model.eval()
idx = torch.randint(0, vocab_size, (1, 10))

with torch.no_grad():
    before, _ = model(idx)

add_lora_ffn(model)

with torch.no_grad():
    after, _ = model(idx)

print("step 0 diff:", (before - after).abs().max().item())


xb_val, yb_val = get_batch("val")
base_w0 = model.blocks[0].ffn.net[0].base.weight.detach().clone()

with torch.no_grad():
    logits_before, loss_before = model(xb_val, yb_val)

trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=1e-3)

total_count = sum(p.numel() for p in model.parameters())
trainable_count = sum(p.numel() for p in trainable_params)
print(f"total: {total_count}, trainable: {trainable_count}")


model.train()
for step in range(500):
    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"step {step}: loss = {loss.item():.4f}")



model.eval()
with torch.no_grad():
    logits_after, loss_after = model(xb_val, yb_val)

layer = model.blocks[0].ffn.net[0]
delta_w = (layer.B @ layer.A) * layer.scale

print("max logit diff:", (logits_after - logits_before).abs().max().item())
print("loss before, after:", f"{loss_before.item():.4f}, {loss_after.item():.4f}")
print("delta_w max:", delta_w.abs().max().item())
print("base:", torch.equal(base_w0, layer.base.weight))
