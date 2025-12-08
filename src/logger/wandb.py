from .base import BaseLogger

try:
    import wandb
except:
    print("wandb not installed.")


class WandbLogger(BaseLogger):
    def __init__(self, cfg):
        super().__init__(cfg)
        wandb.init(
            config= self.hparams,
            **vars(self.logger_cfg),
            )

    def log(self, d: dict = {}, commit: bool = True):
        wandb.log(d, commit=commit)
        return

    def finish(self, ):
        wandb.finish()
        return