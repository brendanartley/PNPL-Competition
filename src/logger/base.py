import json
from types import SimpleNamespace
from abc import ABC, abstractmethod

class BaseLogger(ABC):
    def __init__(self, cfg):
        self.cfg = cfg
        self.logger_cfg = cfg.__dict__.pop("logger_cfg", None)
        self.hparams = {}
        self.process_config(cfg.__dict__)

    def is_json_serializable(self, obj):
        try:
            json.dumps(obj)
            return True
        except TypeError:
            return False

    def process_config(self, cfg, parent_key = None):
        for key, value in cfg.items():
            current_key = f"{parent_key}.{key}" if parent_key is not None else key
            
            if isinstance(value, dict):
                self.process_config(value, current_key)
            elif isinstance(value, SimpleNamespace):
                self.process_config(vars(value), current_key)
            else:
                if self.is_json_serializable(value):
                    self.hparams[current_key] = value
    
    @abstractmethod
    def log(self, d: dict = {}, commit: bool = True):
        pass

    @abstractmethod
    def finish(self):
        pass