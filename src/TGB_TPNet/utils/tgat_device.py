"""Select TGAT execution hardware explicitly. Cluster jobs must get a GPU."""
import os


def tgat_device(torch, gpu=0):
    requested = os.environ.get("TGAT_DEVICE", "cuda")
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable. Use DEVICE=cpu for local checks.")
        return "mps"
    if requested != "cuda":
        raise ValueError("TGAT_DEVICE must be cpu, mps or cuda")
    if gpu < 0 or not torch.cuda.is_available() or gpu >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {gpu} unavailable. Check the Slurm GPU allocation.")
    return f"cuda:{gpu}"


def validation_copy(model, device):
    """Isolate validation from CPU parameters, gradients and optimizer state."""
    from copy import deepcopy

    backbone = model[0]
    # TGAT stores features as plain tensors. Module.to() only handles
    # registered parameters and buffers. The sampler always stays on CPU.
    memo = {id(backbone.neighbor_sampler): backbone.neighbor_sampler}
    for features in (backbone.node_raw_features, backbone.edge_raw_features):
        memo[id(features)] = features.to(device)
    return deepcopy(model, memo).to(device).eval()
