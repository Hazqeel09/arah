"""Donors: pretrained third-party checkpoints that arah reads, never executes.

The format readers live in private modules: :mod:`arah.donor._safetensors` (safetensors
headers and shard indexes), :mod:`arah.donor._pickle` (a restricted pickle walker that
never imports or calls anything a pickle names) and :mod:`arah.donor._torchzip` (torch zip
checkpoints and TorchScript archives, read as zip plus data). They describe where every
tensor's bytes are; they never load a tensor.
"""

from __future__ import annotations
