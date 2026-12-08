"""Where the learned annotators run and how their weights are read.

    device(want)    'cuda' when asked for, or when asked for 'auto' and a graphics card with enough free memory is
                    there; 'cpu' otherwise. LIMBUS_DEVICE (auto | cpu | cuda) sets the default.
    load(path)      a checkpoint read as tensors and plain containers only (torch.load with weights_only=True), so a
                    weights file cannot run code when it is opened
"""
import os

FREE_GB = 1.5           # a card with less free memory than this is left to whoever is using it


def device(want=None):
    import torch
    want = (want or os.environ.get("LIMBUS_DEVICE") or "auto").lower()
    if want == "cpu" or not torch.cuda.is_available():
        if want == "cuda": raise RuntimeError("a graphics card was asked for (cuda) but torch sees none; use --device cpu")
        return "cpu"
    if want == "cuda": return "cuda"
    try:
        free, _total = torch.cuda.mem_get_info()
    except RuntimeError:
        return "cpu"
    return "cuda" if free >= FREE_GB * 1e9 else "cpu"


def threads(n=None):
    """torch's own thread pool sized like the rest of the step (OMP_NUM_THREADS, set by burst.run)"""
    import torch
    n = n or int(os.environ.get("OMP_NUM_THREADS", "2") or 2)
    torch.set_num_threads(max(1, n))
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass                                   # already set in this process


def load(path, dev="cpu"):
    import torch
    return torch.load(path, map_location=dev, weights_only=True)
