"""Same labels and input shapes for the linear and two-stream models."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

SEEDS = (17, 29, 43)


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.driver = nn.Sequential(nn.Linear(25, 16), nn.SiLU())
        self.station = nn.Sequential(nn.Linear(21, 8), nn.SiLU())
        self.pool = nn.Linear(24, 12, bias=False)
        self.reliability = nn.Linear(16+9, 12)
        self.output = nn.Sequential(nn.Linear(28, 12), nn.SiLU(), nn.Linear(12, 1))
        self.skip = nn.Linear(25, 1)

    def joint(self, x):
        u, s = x[:, :25], x[:, 25:].reshape(-1, 3, 21)
        history = self.driver(u)
        local = self.pool(self.station(s).flatten(1))
        weight = torch.sigmoid(self.reliability(torch.cat((history, s[:, :, :3].flatten(1)), 1)))
        hidden = self.output[1](self.output[0](torch.cat((history, weight*local), 1)))
        return (self.output[2](hidden) + self.skip(u)).flatten(), hidden

    def forward(self, x):
        return self.joint(x)[0]


def fit_gate(x, y, w, test, seed, factory=Dual, capture=None):
    torch.manual_seed(seed)
    model = factory()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    x, y, w, test = map(torch.from_numpy, (x, y, w, test))
    model.train()
    for epoch in range(1, 9):
        for ix in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[ix]), y[ix], weight=w[ix])
            loss.backward()
            opt.step()
        if capture is not None:
            capture(epoch, model)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(test)).numpy()


def fit_fold(history, val, test, view):
    assert history[-1]['year'] + 1 == val['year'] == test['year'] - 1
    x = np.concatenate([a['views'][view] for a in history])
    labels = np.concatenate([a['y'] for a in history])
    y = (labels >= 0).astype('float32')
    w = np.array([1., 6., 12., 12.], dtype='float32')[labels+1]
    w /= w.mean()
    scale = StandardScaler().fit(x)
    x = scale.transform(x).clip(-8, 8)
    both = np.vstack((val['views'][view], test['views'][view]))
    z = scale.transform(both).clip(-8, 8)
    lr = LogisticRegression(solver='liblinear', C=.1, random_state=42, max_iter=500)
    lr.fit(x, y, sample_weight=w)
    yield 'linear', lr.predict_proba(z)[:, 1]
    yield 'gate', np.mean([fit_gate(x, y, w, z, seed) for seed in SEEDS], axis=0)
