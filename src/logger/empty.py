from .base import BaseLogger

class NoLogger(BaseLogger):
    def __init__(self, cfg):
        super().__init__(cfg)
        
    def log(self, d: dict = {}, commit: bool = True):
        return
    
    def finish(self, ):
        return