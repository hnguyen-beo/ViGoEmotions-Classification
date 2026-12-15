"""Deterministic graph views of the immutable train-only Pearson artifact.

Rows are receivers, columns are senders: message_i = sum_j A[i,j] * value_j.
Filtering and shuffled controls never read validation/test labels or use the
global training RNG. The original Pearson artifact and its version stay intact.
"""
import math

import numpy as np
import torch

from .label_embeddings import tensor_sha256

GRAPH_VERSION = 'pearson_graph_v2'
GRAPH_OPTIONS = ('signed', 'positive', 'positive_topk',
                 'shuffled_signed', 'shuffled_positive', 'shuffled_positive_topk')
HEAD_OPTIONS = ('embedding_residual', 'gated_logits')


def correlation_options(config):
    """Resolve old configs to the v1 computation; validate explicit v2 options."""
    head = config.get('correlation_head', 'embedding_residual')
    graph = config.get('correlation_graph', 'signed')
    version = config.get('correlation_graph_version', GRAPH_VERSION)
    top_k = config.get('correlation_top_k', 3 if isinstance(graph, str) and 'topk' in graph else None)
    seed = config.get('correlation_graph_seed', 42)
    gate = config.get('correlation_gate_init', .1)
    if head not in HEAD_OPTIONS or graph not in GRAPH_OPTIONS or version != GRAPH_VERSION:
        raise ValueError('Unknown correlation head, graph or graph version')
    if 'topk' in graph:
        if type(top_k) is not int or top_k < 1:
            raise ValueError('correlation_top_k must be a positive integer')
    elif top_k is not None:
        raise ValueError('correlation_top_k only applies to topk graphs')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('correlation_graph_seed must be in [0, 2**32)')
    if type(gate) not in (int, float) or not math.isfinite(gate) or not 0 < gate < 1:
        raise ValueError('correlation_gate_init must be finite and in (0, 1)')
    return dict(correlation_head=head, correlation_graph=graph,
                correlation_graph_version=version, correlation_top_k=top_k,
                correlation_graph_seed=seed, correlation_gate_init=float(gate))


def build_correlation_graph(artifact, config):
    """Build a graph view, with deterministic ID tie breaks and zero-row handling.

    Shuffling reassigns each row's weights to other non-self columns, preserving
    row degree and weight multiset. It is a control, not a new train statistic.
    """
    options = correlation_options(config)
    mode = options['correlation_graph']
    base_mode = mode.removeprefix('shuffled_')
    if base_mode == 'signed':
        graph = artifact['normalized'].detach().cpu().clone()
        values = graph.double().numpy().copy()
    else:
        values = artifact['pearson'].detach().cpu().double().numpy().copy()
        values = np.maximum(values, 0.)
        np.fill_diagonal(values, 0.)
        if 'topk' in mode:
            for i, row in enumerate(values):
                # Stable descending sort resolves ties by ascending label ID.
                keep = np.argsort(-row, kind='stable')[:options['correlation_top_k']]
                row[np.setdiff1d(np.arange(len(row)), keep)] = 0.
        sums = values.sum(axis=1, keepdims=True)
        np.divide(values, sums, out=values, where=sums > 0)
        graph = torch.tensor(values, dtype=torch.float32)
    if mode.startswith('shuffled_'):
        rng = np.random.default_rng(options['correlation_graph_seed'])
        for i in range(len(values)):
            columns = np.flatnonzero(np.arange(len(values)) != i)
            row = values[i, columns].copy()
            shuffled = rng.permutation(row)
            # Avoid an identity shuffle when a distinct assignment exists.
            if len(row) > 1 and np.array_equal(shuffled, row) and np.any(row != row[0]):
                shuffled = np.roll(row, 1)
            values[i, columns] = shuffled
        graph = torch.tensor(values, dtype=torch.float32)
    return graph, {**options, 'graph_sha256': tensor_sha256(graph), 'shape': list(graph.shape),
                   'orientation': 'row_receiver_column_sender',
                   'directed_edges': int(torch.count_nonzero(graph)),
                   'zero_row_ids': torch.where(graph.abs().sum(1) == 0)[0].tolist()}
