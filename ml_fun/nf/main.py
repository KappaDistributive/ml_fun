import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from torch import Tensor, nn


class CouplingLayer(nn.Module):

    def __init__(self, dim: int, hidden: int, n_classes: int):
        super().__init__()
        self.dim_a = dim // 2
        self.dim_b = dim - self.dim_a
        self.hidden = hidden
        self.n_classes = n_classes

        self.net = nn.Sequential(
            nn.Linear(self.dim_a + n_classes, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2 * self.dim_b),
        )
        assert isinstance(self.net[-1].weight, Tensor)
        assert isinstance(self.net[-1].bias, Tensor)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def get_a(self, x: Tensor, y: Tensor) -> Tensor:
        a = x
        if self.n_classes > 0:
            y = F.one_hot(y, num_classes=self.n_classes).to(y.device)
            a = torch.cat([x, y], dim=1)
        return a

    def forward(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Returns (z, logdet), where logdet = log|det dz/dx| per sample."""
        x_a, x_b = x.split([self.dim_a, self.dim_b], dim=1)
        a = self.get_a(x_a, y)
        s, t = self.net(a).chunk(2, dim=1)
        z_b = x_b * torch.exp(s) + t
        return torch.cat([x_a, z_b], dim=1), s.sum(dim=1)

    def inverse(self, z: Tensor, y: Tensor) -> Tensor:
        z_a, z_b = z.split([self.dim_a, self.dim_b], dim=1)
        a = self.get_a(z_a, y)
        s, t = self.net(a).chunk(2, dim=1)
        x_b = (z_b - t) * torch.exp(-s)
        return torch.cat([z_a, x_b], dim=1)


class Flow(nn.Module):
    def __init__(self, dim: int, n_layers: int, hidden: int, n_classes: int):
        super().__init__()
        self.dim = dim
        self.layers = nn.ModuleList(
            [CouplingLayer(dim, hidden, n_classes) for _ in range(n_layers)]
        )

    def forward(self, x: Tensor, y: Tensor):
        logdet = x.new_zeros(len(x))
        for layer in self.layers:
            x, layer_logdet = layer(x, y)
            logdet = logdet + layer_logdet
            x = x.flip(1)
        return x, logdet

    def inverse(self, z: Tensor, y: Tensor):
        for layer in reversed(self.layers):
            assert isinstance(layer, CouplingLayer)
            z = z.flip(1)
            z = layer.inverse(z, y)
        return z

    def log_prob(self, x: Tensor, y: Tensor) -> Tensor:
        z, logdet = self(x, y)
        log_pz = -0.5 * (z**2 + math.log(2 * math.pi)).sum(dim=1)
        return log_pz + logdet

    @torch.no_grad()
    def sample(self, y: Tensor) -> Tensor:
        p = next(self.parameters())
        z = torch.randn(len(y), self.dim, device=p.device)
        return self.inverse(z, y)


def get_device() -> torch.device:
    kind = "cpu"
    if torch.cuda.is_available():
        kind = "cuda"
    elif torch.backends.mps.is_available():
        kind = "mps"
    return torch.device(kind)


def moon_samples(n: int, device: torch.device) -> tuple[Tensor, Tensor]:
    x, y = make_moons(
        n_samples=n, noise=0.05, random_state=torch.randint(0, 2**30, (1,)).item()
    )
    x = torch.as_tensor(x, dtype=torch.float32).to(device)
    y = torch.as_tensor(y, dtype=torch.long).to(device)
    return x, y


def exp_moon() -> None:
    device = get_device()
    print(f"Using device: {device}")
    flow = Flow(dim=2, n_layers=6, hidden=64, n_classes=2).to(device)
    flow.train()
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)

    for step in range(1, 601):
        x, y = moon_samples(1_000, device)
        loss = -flow.log_prob(x, y).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 1 or step % 100 == 0:
            print(f"step {step:5d}   loss {loss.item():.3f}")

    plt_moon(flow, device)


@torch.no_grad()
def plt_moon(flow: Flow, device: torch.device, n_samples: int = 500) -> None:
    n_samples_zero = n_samples // 2
    n_samples_one = n_samples - n_samples_zero
    labels = torch.cat(
        [
            torch.zeros(n_samples_zero, dtype=torch.long),
            torch.ones(n_samples_one, dtype=torch.long),
        ],
        dim=0,
    ).to(device)

    before = flow.training
    try:
        flow.eval()
        samples = flow.sample(labels)
    finally:
        flow.train(before)

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    samples = samples.cpu()
    ax.scatter(x=samples[:, 0], y=samples[:, 1], c=labels.cpu())
    output_dir = Path(__file__).parent / "data"
    output_dir.mkdir(exist_ok=True)
    fig.savefig(output_dir / "sample.png")
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(0)
    exp_moon()
