import torch
import time

device = torch.device("cuda")

x = torch.randn(6000, 6000, device=device)

start = time.time()
for _ in range(10):
    y = x @ x
torch.cuda.synchronize()
end = time.time()

print("Done in:", end - start, "seconds")
print("Device:", y.device)
