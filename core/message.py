"""
Message Module
==============

This module defines message classes for communication between TSO and DSO
controllers in the cascaded OFO framework.

Four message types are defined:
    - SetpointMessage: TSO to DSO, contains reactive power setpoints
    - CapabilityMessage: DSO to TSO, contains reactive power capability bounds
    - ShuntDisturbanceMessage: TSO to DSO, signals a TSO-owned shunt step
      change at a tertiary bus inside the DSO's network so the DSO can
      apply a rank-1 Sherman–Morrison update to its cached Jacobian
      inverse without re-measuring or re-running pp.runpp.
      carries the boundary-voltage corridor setpoint and the consistency price
      for each shared tie line (V-coordination + Q_tie soft cap scheme).

Author: Manuel Schwenke
Date: 2025-02-05
"""

from typing import Optional

import numpy as np
from numpy.typing import NDArray


class SetpointMessage:
    """
    Message from TSO controller to subordinate DSO controller.
    
    This message communicates the desired reactive power setpoints at the
    TSO-DSO interface transformers. The DSO controller shall track these
    setpoints whilst respecting local constraints.
    
    Attributes
    ----------
    source_controller_id : str
        Identifier of the sending controller (TSO).
    target_controller_id : str
        Identifier of the receiving controller (DSO).
    iteration : int
        OFO iteration index at which this message was generated.
    interface_transformer_indices : NDArray[np.int64]
        Pandapower transformer indices for the TSO-DSO interfaces.
    q_setpoints_mvar : NDArray[np.float64]
        Reactive power setpoints in Mvar for each interface transformer.
        Sign convention: pandapower load convention at HV port
        (positive = Q flowing from HV bus into transformer).
    """
    
    def __init__(
        self,
        source_controller_id: str,
        target_controller_id: str,
        iteration: int,
        interface_transformer_indices: NDArray[np.int64],
        q_setpoints_mvar: NDArray[np.float64],
    ) -> None:
        """
        Initialise a SetpointMessage.
        
        Parameters
        ----------
        source_controller_id : str
            Identifier of the sending controller.
        target_controller_id : str
            Identifier of the receiving controller.
        iteration : int
            OFO iteration index.
        interface_transformer_indices : NDArray[np.int64]
            Interface transformer indices.
        q_setpoints_mvar : NDArray[np.float64]
            Reactive power setpoints in Mvar.
        """
        self.source_controller_id = source_controller_id
        self.target_controller_id = target_controller_id
        self.iteration = iteration
        self.interface_transformer_indices = interface_transformer_indices
        self.q_setpoints_mvar = q_setpoints_mvar
    
    @property
    def n_interfaces(self) -> int:
        """Return the number of interface transformers in this message."""
        return len(self.interface_transformer_indices)


class ShuntDisturbanceMessage:
    """
    Message from TSO controller to subordinate DSO controller signalling
    that a TSO-owned shunt physically located inside the DSO's network
    has just changed step.

    The recipient DSO does **not** rebuild its Jacobian from a fresh
    ``pp.runpp`` call; instead it applies a rank-1 Sherman–Morrison
    update to its cached reduced Jacobian inverse for the susceptance
    change at the shunt bus.  The cached operating point (V, θ) is
    preserved.  The DSO's H cache is invalidated so the next
    ``step(measurement)`` call rebuilds H from the updated
    ``dV_dQ_reduced`` — refreshing the OLTC sensitivities of the
    affected 3-winding transformer with the correct shunt-coupling term.

    The DSO never sees the shunt as a *control variable*
    (``shunt_bus_indices`` stays ``[]``); the message only refreshes the
    DSO's cached model.

    Attributes
    ----------
    source_controller_id : str
        Identifier of the sending controller (TSO).
    target_controller_id : str
        Identifier of the receiving controller (DSO).
    iteration : int
        OFO iteration index at which this message was generated.
    shunt_bus_indices : NDArray[np.int64]
        Pandapower bus indices of the shunts that changed step.
    shunt_steps : NDArray[np.int64]
        New shunt states (post-switch), one per entry in
        ``shunt_bus_indices``.  Convention: ``-1`` capacitor on,
        ``0`` off, ``+1`` reactor on.
    shunt_q_steps_mvar : NDArray[np.float64]
        Rated reactive power per step at V = 1 pu [Mvar] for each
        shunt (used by the SMW update to compute ΔY_bb).
    """

    def __init__(
        self,
        source_controller_id: str,
        target_controller_id: str,
        iteration: int,
        shunt_bus_indices: NDArray[np.int64],
        shunt_steps: NDArray[np.int64],
        shunt_q_steps_mvar: NDArray[np.float64],
        shunt_indices: Optional[NDArray[np.int64]] = None,
    ) -> None:
        """
        Initialise a ShuntDisturbanceMessage.

        Parameters
        ----------
        source_controller_id : str
            Identifier of the sending controller.
        target_controller_id : str
            Identifier of the receiving controller.
        iteration : int
            OFO iteration index.
        shunt_bus_indices : NDArray[np.int64]
            Pandapower bus indices of the shunts that changed step.
        shunt_steps : NDArray[np.int64]
            Post-switch states (e.g. ``{-1, 0, +1}`` for bipolar, or
            ``{0 … N}`` for an MSC / MSR lattice).
        shunt_q_steps_mvar : NDArray[np.float64]
            Rated Q per step at V = 1 pu [Mvar].
        shunt_indices : NDArray[np.int64], optional
            Pandapower ``net.shunt`` indices of the changed devices (parallel
            to ``shunt_bus_indices``).  Required to disambiguate when a single
            tertiary bus hosts more than one bank (e.g. an MSC and an MSR);
            ``None`` (default) keeps the legacy bus-only lookup.
        """
        self.source_controller_id = source_controller_id
        self.target_controller_id = target_controller_id
        self.iteration = iteration
        self.shunt_bus_indices = np.asarray(shunt_bus_indices, dtype=np.int64)
        self.shunt_steps = np.asarray(shunt_steps, dtype=np.int64)
        self.shunt_q_steps_mvar = np.asarray(shunt_q_steps_mvar, dtype=np.float64)
        self.shunt_indices = (
            None if shunt_indices is None
            else np.asarray(shunt_indices, dtype=np.int64)
        )

    @property
    def n_shunts(self) -> int:
        """Return the number of shunts referenced by this message."""
        return len(self.shunt_bus_indices)


class CapabilityMessage:
    """
    Message from DSO controller to superordinate TSO controller.
    
    This message communicates the current reactive power capability bounds
    at the TSO-DSO interface. The bounds are operating-point-dependent and
    derived from DER capabilities and local network constraints.
    
    The TSO controller uses these bounds as constraints when determining
    the reactive power setpoints for the next iteration.
    
    Attributes
    ----------
    source_controller_id : str
        Identifier of the sending controller (DSO).
    target_controller_id : str
        Identifier of the receiving controller (TSO).
    iteration : int
        OFO iteration index at which this message was generated.
    interface_transformer_indices : NDArray[np.int64]
        Pandapower transformer indices for the TSO-DSO interfaces.
    q_min_mvar : NDArray[np.float64]
        Minimum achievable Q change at each interface in Mvar (delta from
        current operating point).
        Sign convention: pandapower load convention at HV port
        (positive = Q flowing from HV bus into transformer).
    q_max_mvar : NDArray[np.float64]
        Maximum achievable Q change at each interface in Mvar (delta from
        current operating point).
        Sign convention: pandapower load convention at HV port
        (positive = Q flowing from HV bus into transformer).
    """
    
    def __init__(
        self,
        source_controller_id: str,
        target_controller_id: str,
        iteration: int,
        interface_transformer_indices: NDArray[np.int64],
        q_min_mvar: NDArray[np.float64],
        q_max_mvar: NDArray[np.float64],
        q_neutral_mvar: Optional[NDArray[np.float64]] = None,
        q_common_min_mvar: Optional[NDArray[np.float64]] = None,
        q_common_max_mvar: Optional[NDArray[np.float64]] = None,
        facet_normals: Optional[NDArray[np.float64]] = None,
        facet_lo_mvar: Optional[NDArray[np.float64]] = None,
        facet_hi_mvar: Optional[NDArray[np.float64]] = None,
    ) -> None:
        """
        Initialise a CapabilityMessage.
        
        Parameters
        ----------
        source_controller_id : str
            Identifier of the sending controller.
        target_controller_id : str
            Identifier of the receiving controller.
        iteration : int
            OFO iteration index.
        interface_transformer_indices : NDArray[np.int64]
            Interface transformer indices.
        q_min_mvar : NDArray[np.float64]
            Minimum reactive power capabilities in Mvar.
        q_max_mvar : NDArray[np.float64]
            Maximum reactive power capabilities in Mvar.
        """
        self.source_controller_id = source_controller_id
        self.target_controller_id = target_controller_id
        self.iteration = iteration
        self.interface_transformer_indices = interface_transformer_indices
        self.q_min_mvar = q_min_mvar
        self.q_max_mvar = q_max_mvar
        #: Neutral point per interface [Mvar, ABSOLUTE, load convention at the
        #: HV port]: the flow with every subordinate converter at Q = 0,
        #: ``Q_j - sum_i s_ji Q_i`` from the subordinate's own interface
        #: sensitivities.  One scalar per coupler, read only by the classical
        #: reference with sub-transmission access (S2); ``None`` if not sent.
        self.q_neutral_mvar = q_neutral_mvar
        #: Common endpoints per interface [Mvar, delta from the current flow,
        #: same convention as q_min/q_max] (2026-11-20): the lower and the
        #: higher of the two flow changes with ALL converters at their lower
        #: or at their upper bound.  Read by S2 instead of q_min/q_max, so
        #: that S2 keeps its realisable line under the joint box; equal to
        #: the interval form when every converter column has one sign.
        #: ``None`` if not sent (S2 then reads q_min/q_max).
        self.q_common_min_mvar = q_common_min_mvar
        self.q_common_max_mvar = q_common_max_mvar
        #: Zonotope CAIR (2026-11-20, ``dso_cair_mode="zonotope"``): the set of
        #: interface-flow changes the subordinate can realise jointly, in
        #: half-space form  facet_lo <= N dq <= facet_hi,  with N =
        #: ``facet_normals`` (n_facets x n_interfaces, columns in the order of
        #: ``interface_transformer_indices``) and dq the change from the
        #: present flows [Mvar, load convention at the HV port].  ``None`` if
        #: not sent (interval CAIR only).
        self.facet_normals = facet_normals
        self.facet_lo_mvar = facet_lo_mvar
        self.facet_hi_mvar = facet_hi_mvar

    @property
    def n_interfaces(self) -> int:
        """Return the number of interface transformers in this message."""
        return len(self.interface_transformer_indices)
