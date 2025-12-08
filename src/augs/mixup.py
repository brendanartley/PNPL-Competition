import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Beta

class Mixup(nn.Module):
    def __init__(self, beta, mixadd=False):
        super().__init__()
        self.beta_distribution = Beta(beta, beta)
        self.mixadd = mixadd

    def forward(self, X, Y, Z=None):
        b = X.shape[0]
        coeffs = self.beta_distribution.rsample(torch.Size((b,))).to(X.device)

        X_coeffs = coeffs.view((-1,) + (1,) * (X.ndim - 1))
        Y_coeffs = coeffs.view((-1,) + (1,) * (Y.ndim - 1))
        
        perm = torch.randperm(X.size(0))
        X_perm = X[perm]
        Y_perm = Y[perm]
        
        X = X_coeffs * X + (1 - X_coeffs) * X_perm

        if self.mixadd:
            Y = (Y + Y_perm).clip(0, 1)
        else:
            Y = Y_coeffs * Y + (1 - Y_coeffs) * Y_perm

        if Z is not None:
            return X, Y, Z

        return X, Y
