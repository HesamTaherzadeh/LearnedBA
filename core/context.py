import gc
import time
import torch
from omegaconf import DictConfig


class ExperimentContext:
    """Top-level context manager for a BA optimization run.

    Usage:
        with ExperimentContext(cfg) as ctx:
            run_something(cfg, ctx)
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self._start_time: float = 0.0
        self._final_rmse: float | None = None

    def __enter__(self) -> "ExperimentContext":
        self._start_time = time.time()
        method = self.cfg.get("method", "unknown")
        print(f"\n{'='*60}")
        print(f"  Method : {method}")
        print(f"  Device : {self.device}")
        print(f"{'='*60}\n")
        return self

    def __exit__(self, *_):
        elapsed = time.time() - self._start_time
        print(f"\n{'='*60}")
        if self._final_rmse is not None:
            print(f"  Final RMSE : {self._final_rmse:.6f} px")
        print(f"  Total time : {elapsed:.1f} s")
        print(f"{'='*60}\n")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def log(self, msg: str) -> None:
        elapsed = time.time() - self._start_time
        print(f"[{elapsed:7.1f}s] {msg}")

    def set_final_rmse(self, value: float) -> None:
        self._final_rmse = value
