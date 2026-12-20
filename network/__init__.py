"""
Network Module
==============

Provides the combined TUDA benchmark network builder (used as a test fixture).

Classes
-------
NetworkMetadata
    Structured metadata describing the elements of the combined network.

Functions
---------
build_tuda_net
    Build the combined 380/110/20 kV TSO–DSO benchmark network.
"""

from network.build_tuda_net import build_tuda_net, NetworkMetadata

__all__ = [
    "build_tuda_net",
    "NetworkMetadata",
]
