"""Where the networks run, and how their trained weights are read.

The two weights files are not part of the repository. They are looked for in the folder named by LIMBUS_MODELS, else in
`models/` of the repository or of the working directory; docs/weights.md lists them.
"""
import hashlib
import os
import pathlib

FREE_GB = 1.5          # a graphics card with less free memory is left to whoever is using it
FILES = {              # sha256 of the weights the measured accuracy belongs to
    "limbustrack_step_v1.pt": "8b1608c7107dabcf2d0b4a02b33ba025ac2668177f71fc365f627dfbdd552859",
    "limbustrack_seed_v1.pt": "883626c597843bdd1c28f020fc70939a7b0c82f93d52473c7f18c65521446fb8",
}


class WeightsMissing(FileNotFoundError):
    pass


def pick_device(want="auto"):
    """'auto': the graphics card when one with enough free memory is there, else the processor"""
    import torch
    want = (want or "auto").lower()
    if want == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        if want != "auto":
            raise RuntimeError("a graphics card was asked for, but torch sees none; use device='cpu'")
        return "cpu"
    if want != "auto":
        return want
    try:
        free, _ = torch.cuda.mem_get_info()
    except RuntimeError:
        return "cpu"
    return "cuda" if free >= FREE_GB * 1e9 else "cpu"


def models_folder(folder=None):
    """the folder that is asked for, or the first one that holds the weights"""
    if folder or os.environ.get("LIMBUS_MODELS"):
        return pathlib.Path(folder or os.environ["LIMBUS_MODELS"])
    places = [pathlib.Path(__file__).resolve().parent.parent / "models", pathlib.Path.cwd() / "models"]
    return next((p for p in places if all((p / f).is_file() for f in FILES)), places[0])


def missing(folder=None):
    """the weights files that are not there"""
    return [f for f in FILES if not (models_folder(folder) / f).is_file()]


def missing_text(folder=None):
    return (f"{' and '.join(missing(folder))} not found in {models_folder(folder)}. Copy the weights there, or name their folder in "
            "LIMBUS_MODELS (limbustrack/docs/weights.md)")


def checksum(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_models(device="cpu", folder=None, check=True):
    """(StepNet, SeedNet) with the trained weights, ready to run. check: refuse a file that is not the published one"""
    import torch
    from .network import SeedNet, StepNet
    where = models_folder(folder)
    if missing(folder):
        raise WeightsMissing(missing_text(folder))
    nets = []
    for name, net in zip(FILES, (StepNet(), SeedNet())):
        if check and checksum(where / name) != FILES[name]:
            raise ValueError(f"{where / name} is not the file this version was measured with (sha256 differs); "
                             "load_models(check=False) loads it all the same")
        net.load_state_dict(torch.load(where / name, map_location="cpu", weights_only=True))     # tensors only: no code
        nets.append(net.to(device).eval())
    return tuple(nets)
