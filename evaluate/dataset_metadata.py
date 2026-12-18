"""Verified dataset-level temporal metadata and its evidence basis."""

TIMESTAMP_METADATA = {
    "tgbl-wiki": {
        "unit": "seconds",
        "origin": "relative_observation_start",
        "verification": "verified",
        "dataset_version": 2,
        "evidence": {
            "paper": "Huang et al., Temporal Graph Benchmark, arXiv:2307.01026, Section 4 (one-month observation window)",
            "archive": "tgbl-wiki-v2.zip: raw timestamp range 0..2678373",
            "preprocessing": "py-tgb 2.3.0 load_edgelist_wiki copies the raw timestamp column without rescaling",
        },
    },
}


def timestamp_metadata(dataset_name: str) -> dict:
    """Return metadata without silently assigning units to unknown datasets."""
    return dict(TIMESTAMP_METADATA.get(dataset_name, {
        "unit": "unknown",
        "origin": "unknown",
        "verification": "unverified",
    }))
