from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import TimeSeriesTransformer1d
from src.augs import Mixup

from ._base import BaseModel

class Net(BaseModel):
    def __init__(
        self,
        cfg: SimpleNamespace,
        inference_mode: bool = False,
    ):
        super().__init__(cfg=cfg, inference_mode=inference_mode)
        self.cfg= cfg
        self.inference_mode= inference_mode

        self.dropout = nn.Dropout1d(p=self.cfg.drop_p)
        self.mixup = Mixup(cfg.mixup_beta)
        
        self.backbone_1d = TimeSeriesTransformer1d(
            **vars(cfg.encoder_cfg),
        )

    def forward(self, batch):

        # Augs
        if self.training:
            x= batch["input"].float()
            y= batch["target"].float()
            b,c,seq= x.shape

            if torch.rand(1)[0] < self.cfg.mixup_p:
                x, y = self.mixup(x, y)

        else:
            x = batch

        # Backbone
        x = self.dropout(x)
        x = self.backbone_1d(x)
        x = x.squeeze(1)

        # Return dict
        if self.training:
            loss= self.loss_fn(x, y)
            return {
                "loss": loss,
                "logits": x,
            }
        else:
            # sliding_window_inference function expects channel dim
            x = x.unsqueeze(1)
            return x


if __name__ == "__main__":
    from src.configs.tst1d import cfg
    from src.utils import count_parameters

    batch= {
        "input": torch.ones(1, 306, cfg.seq_len).cuda(),
        "target": torch.zeros(1, cfg.seq_len).cuda()
    }

    m= Net(cfg).cuda()#.eval()
    print("n_params: {:_}".format(count_parameters(m)))

    print(batch["input"].shape)
    d= m(batch)
    print(d["logits"].shape)
    print(d["loss"])