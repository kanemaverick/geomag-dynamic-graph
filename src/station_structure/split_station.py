"""Two activation paths using the exact weights of the joint station layer."""
import torch
from torch import nn
from torch.nn import functional as F

from dual import Dual

VIEWS = ('real_split', 'real_joint', 'perm_split', 'perm_joint', 'real_sham')


class Separate(nn.Sequential):
    def __init__(self, layer, first):
        super().__init__(*layer)
        mask = torch.zeros(21, dtype=torch.bool)
        mask[list(first)] = True
        assert int(mask.sum()) == 9
        self.register_buffer('first', mask, persistent=False)

    def forward(self, s):
        w = self[0].weight
        a = F.linear(s, w * self.first, self[0].bias)
        b = F.linear(s, w * ~self.first)
        return self[1](a) + self[1](b)


class Split(Dual):
    first = tuple(range(9))

    def __init__(self):
        super().__init__()
        self.station = Separate(self.station, self.first)


class Sham(Split):
    first = (0, 1, 2, 3, 4, 11, 12, 19, 20)
