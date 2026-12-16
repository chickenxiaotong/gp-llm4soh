"""Frozen pretrained sequence backbone with structural retrieval.

The retained decoder layers are loaded from the OPT-125M checkpoint and
kept frozen. The connection between the backbone hidden space (768) and
the adapter space (d_model = 128) is shown as abstract operations so that
the computation flow is explicit without committing to a specific
implementation of the space conversion.

Pseudocode for the retained decoder layers:

    for layer_index, layer in enumerate(first_two_decoder_layers(OPT-125M)):
        H = layer(H)
        H = structural_injection_interface(
            H, E_graph, layer_index
        )

Each retained layer performs structural retrieval. The parameter sharing
strategy between layers is not specified here.

The adapter-space computation inside the injector is shown in
injector.py. The 768 <-> 128 connection itself is not expanded here.
"""

import torch.nn as nn


class FrozenOPTBackbone(nn.Module):
    """Two retained decoder layers with per-layer structural retrieval."""

    def __init__(self):
        super().__init__()
        self.decoder_layers = load_first_two_opt_layers(frozen=True)

    def forward(self, H_backbone, E_graph):
        for layer_index, layer in enumerate(self.decoder_layers):
            H_backbone = layer(H_backbone)
            H_backbone = structural_injection_interface(
                H_backbone, E_graph, layer_index
            )
        return H_backbone


def structural_injection_interface(H_backbone, E_graph, layer_index):
    """Abstract interface for structural retrieval at a decoder layer.

    Each retained decoder layer performs structural retrieval. The
    injector operates in the adapter space; the exact space conversion
    and the parameter sharing strategy between layers are not expanded
    here.
    """
    raise NotImplementedError


def load_first_two_opt_layers(frozen=True):
    """Pseudocode for loading the first two OPT decoder layers.

    Pseudocode:
        model = load_pretrained("opt-125m")
        layers = model.decoder.layers[:2]
        if frozen:
            for p in layers.parameters():
                p.requires_grad = False
    """
    return [FrozenDecoderLayer() for _ in range(2)]


class FrozenDecoderLayer(nn.Module):
    """Abstract frozen pretrained decoder operation."""

    def forward(self, H):
        # Abstract pretrained OPT decoder operation.
        raise NotImplementedError
