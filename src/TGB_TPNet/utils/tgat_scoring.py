"""TGAT evaluation only. Never apply this to stochastic training samples."""
import os

import numpy as np
import torch


def scoring_mode():
    mode = os.environ.get("TGAT_SCORING", "joint")
    if mode not in ("legacy", "joint"):
        raise ValueError("TGAT_SCORING must be legacy or joint")
    return mode


def joint_embeddings(backbone, src, dst, times, negatives, neighbors, reuse_source):
    """Return positives first, then the original query-major negative rows.

    Separate singleton and batched kernels can break exact ties between nodes
    with identical histories. Batch both the destination encoder and the head.
    """
    count = len(negatives) // len(src)
    destinations = np.concatenate((dst, negatives))
    all_times = np.concatenate((times, np.repeat(times, count)))

    def embed(nodes, timestamps):
        return backbone.compute_node_temporal_embeddings(
            node_ids=nodes, node_interact_times=timestamps,
            current_layer_num=backbone.num_layers, num_neighbors=neighbors)

    if reuse_source:
        positive = embed(src, times)
        sources = torch.cat((positive, positive.repeat_interleave(count, dim=0)))
    else:
        sources = embed(np.concatenate((src, np.repeat(src, count))), all_times)
    return sources, embed(destinations, all_times)
