"""
Base Controller Module
======================

This module defines the abstract base class for OFO controllers.

The base controller implements the common OFO iteration logic:
    u^{k+1} = u^k + σ(u^k, d^k, y^k)

where σ is the solution to the MIQP optimisation problem.

The controller maintains:
- A cached NetworkState for Jacobian-based sensitivity computation
- An ActuatorBounds instance for operating-point-dependent limits
- An MIQPSolver instance for solving the optimisation problem

References
----------
[1] Schwenke et al., PSCC 2026, Eq. (22) - OFO iteration update (alpha=1)
[2] Schwenke et al., PSCC 2026, Eq. (23)-(27) - MIQP formulation

Author: Manuel Schwenke
Date: 2025-02-06
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Mapping, Union
import numpy as np
from numpy.typing import NDArray

from core.network_state import NetworkState
from core.measurement import Measurement
from core.actuator_bounds import ActuatorBounds
from core.der_mapping import DERMapping
from sensitivity.jacobian import JacobianSensitivities
from optimisation.miqp_solver import (
    MIQPSolver,
    MIQPResult,
    build_miqp_problem,
)
from controller.g_w_adapter import (
    GwAdaptMeta,
    GwAdapter,
    make_adapter_from_class_indices,
)


@dataclass(frozen=True)
class OFOParameters:
    """
    Tuning parameters for the OFO controller.
    
    These parameters control the behaviour of the OFO iteration and the
    MIQP objective function weighting.
    
    Attributes
    ----------
    g_w : float or NDArray[np.float64]
        Weight for control variable changes (w^T G_w w term).
        Penalises large changes in setpoints per iteration.
        Either a scalar (uniform for all variables), a 1-D array of
        length n_total with per-variable diagonal weights, or a 2-D
        symmetric (n_total x n_total) matrix for coupled weights
        (e.g. OLTC cross-penalties).
    g_u : float or NDArray[np.float64]
        Weight for control variable usage (regularisation).
        Penalises deviation from zero/neutral setpoints.
        Either a scalar (uniform for all variables) or an array of
        length n_total with per-variable weights.  Set to 0 for
        actuators that should not be regularised (e.g. OLTC, shunt).
    g_z : float or NDArray[np.float64]
        Weight for slack variables (soft constraint violations).
        Higher values enforce output constraints more strictly.
        Either a scalar (uniform for all outputs) or a 1-D array
        of length n_outputs with per-output weights.  Use lower
        values for outputs that cannot be tightly controlled
        (e.g. branch currents in a reactive-power controller).
    max_iter_per_step : int
        Maximum MIQP solver iterations per OFO step.
    solver_verbose : bool
        Whether to print solver output for debugging.
    """
    g_w: Union[float, NDArray[np.float64]]
    g_z: Union[float, NDArray[np.float64]]
    g_u: Union[float, NDArray[np.float64]] = 0.0
    alpha: float = 1.0
    """OFO step-size for continuous actuators.  Decoupled from g_w so that
    stability (controlled by alpha) and MIQP action amplitude (controlled
    by g_w) are independent.  Discrete actuators always use alpha=1.
    Set to 2/lambda_max(M) × safety_factor after stability analysis."""
    max_iter_per_step: int = 100
    solver_verbose: bool = False
    int_max_step: int = 1
    int_cooldown: int = 5
    """Number of controller iterations an integer actuator is locked after
    switching (lock until iteration k+1+int_cooldown).  5 since 2026-10-14
    (thesis Ch 3: 100 s at T_STS = 20 s, 15 min at T_TS = 180 s)."""
    int_cooldown_s: float = 0.0
    """Wall-clock cooldown (simulation seconds) for OLTC integer
    variables.  When > 0 and the caller threads ``sim_time_s`` into
    :meth:`BaseOFOController.step`, every OLTC index reported by
    :meth:`_get_oltc_integer_indices` is locked for ``int_cooldown_s``
    seconds after each tap change, in addition to the iteration-based
    :attr:`int_cooldown` lock that governs all integer variables
    (including shunts).  Default 0 keeps the wall-clock cooldown
    disabled — existing call sites and tests that pass ``Measurement``
    positionally see no behaviour change."""
    adapt_g_w_classes: tuple[str, ...] = ()
    """Tuple of actuator-class names whose g_w entries are updated online
    by :class:`controller.g_w_adapter.GwAdapter` (paper Eq. 16, sign-only
    rule).  Each subclass exposes the available class names via
    :meth:`BaseOFOController._actuator_class_indices`.  Empty by default,
    which disables adaptation and preserves the static baseline behaviour."""
    g_w_adapt_meta: Union[
        GwAdaptMeta, Mapping[str, GwAdaptMeta]
    ] = field(default_factory=GwAdaptMeta)
    """Meta-parameters for the per-class adaptation rule.

    Either a single :class:`GwAdaptMeta` applied uniformly to every
    adapted class (v1 form), **or** a ``Mapping[class_name, GwAdaptMeta]``
    selecting per-class β₁, β₂, t_min, t_max.  ``deadband_rel`` is a
    property of the adapter as a whole, so when a mapping is provided
    the kernel uses the value from the first class (callers should set
    it uniformly across classes; see
    :meth:`configs.config.MultiTSOConfig.make_g_w_adapt_meta`).
    """

    def __post_init__(self) -> None:
        """Validate parameters after initialisation."""
        g_w_arr = np.asarray(self.g_w)
        if g_w_arr.ndim <= 1 and np.any(g_w_arr < 0):
            raise ValueError(f"g_w diagonal must be non-negative, got {self.g_w}")
        if g_w_arr.ndim == 2 and g_w_arr.shape[0] != g_w_arr.shape[1]:
            raise ValueError(
                f"g_w matrix must be square, got shape {g_w_arr.shape}"
            )
        g_u_arr = np.asarray(self.g_u)
        if np.any(g_u_arr < 0):
            raise ValueError(f"g_u must be non-negative, got {self.g_u}")
        g_z_arr = np.asarray(self.g_z)
        if np.any(g_z_arr < 0):
            raise ValueError(f"g_z must be non-negative, got {self.g_z}")
        # Coerce list/sequence inputs to a hashable tuple for the frozen
        # dataclass and validate names are strings.
        if not isinstance(self.adapt_g_w_classes, tuple):
            object.__setattr__(
                self, "adapt_g_w_classes", tuple(self.adapt_g_w_classes),
            )
        for name in self.adapt_g_w_classes:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"adapt_g_w_classes must be a tuple of non-empty "
                    f"strings, got {self.adapt_g_w_classes!r}"
                )


@dataclass
class ControllerOutput:
    """
    Output of a single OFO controller iteration.
    
    This class contains the results of one call to `controller.step()`,
    including the new setpoints and diagnostic information.
    
    Attributes
    ----------
    iteration : int
        The OFO iteration index after this step.
    u_new : NDArray[np.float64]
        New control variable values after the update.
        Order: [continuous variables, integer variables].
    u_continuous : NDArray[np.float64]
        New continuous control variable values (e.g., DER Q setpoints).
    u_integer : NDArray[np.int64]
        New integer control variable values (e.g., OLTC tap positions).
    y_predicted : NDArray[np.float64]
        Predicted output values after applying new setpoints.
    sigma : NDArray[np.float64]
        The optimisation result σ^k (change direction).
    z_slack : NDArray[np.float64]
        Slack variable values (constraint violations).
    objective_value : float
        MIQP objective function value at the solution.
    solver_status : str
        Status string from the MIQP solver.
    solve_time_s : float
        Solver computation time in seconds.
    objective_terms : dict[str, float], optional
        Plant-level objective Φ(y^k, u^k) split by term, evaluated on the
        same measurement and at the same linearisation point as the
        gradient of this step (see :meth:`BaseOFOController.objective_terms`).
        ``objective_value`` is the optimum of the step QP (the predicted
        change of the local model); this is the cost the steps descend.
        ``None`` for controllers that do not define Φ.
    """
    iteration: int
    u_new: NDArray[np.float64]
    u_continuous: NDArray[np.float64]
    u_integer: NDArray[np.int64]
    y_predicted: NDArray[np.float64]
    sigma: NDArray[np.float64]
    z_slack: NDArray[np.float64]
    objective_value: float
    solver_status: str
    solve_time_s: float
    objective_terms: Optional[Dict[str, float]] = None

    @property
    def is_optimal(self) -> bool:
        """Check if the solver found an optimal solution."""
        return self.solver_status == 'optimal'
    
    @property
    def is_feasible(self) -> bool:
        """Check if the solver found a feasible solution."""
        return self.solver_status in ('optimal', 'optimal_inaccurate')


class BaseOFOController(ABC):
    """
    Abstract base class for Online Feedback Optimisation controllers.
    
    This class implements the common OFO iteration logic and provides
    abstract methods that must be implemented by concrete subclasses
    (TSOController, DSOController) for problem-specific behaviour.
    
    The OFO update rule is:
        u^{k+1} = u^k + σ^k
    
    where σ^k is the solution to the MIQP problem:
        σ^k = argmin g(w, z, Δs)
        s.t.  input and output constraints
    
    Attributes
    ----------
    controller_id : str
        Unique identifier for this controller instance.
    params : OFOParameters
        Tuning parameters for the OFO algorithm.
    network_state : NetworkState
        Cached network state for sensitivity computation.
    actuator_bounds : ActuatorBounds
        Operating-point-dependent actuator limits.
    sensitivities : JacobianSensitivities
        Jacobian-based sensitivity calculator.
    solver : MIQPSolver
        MIQP solver instance.
    iteration : int
        Current OFO iteration index.
    u_current : NDArray[np.float64]
        Current control variable values.
    """
    
    def __init__(
        self,
        controller_id: str,
        params: OFOParameters,
        network_state: NetworkState,
        actuator_bounds: ActuatorBounds,
        sensitivities: JacobianSensitivities,
    ) -> None:
        """
        Initialise the base OFO controller.
        
        Parameters
        ----------
        controller_id : str
            Unique identifier for this controller.
        params : OFOParameters
            Tuning parameters for the OFO algorithm.
        network_state : NetworkState
            Cached network state from a converged power flow.
        actuator_bounds : ActuatorBounds
            Actuator limits calculator.
        sensitivities : JacobianSensitivities
            Jacobian-based sensitivity calculator.
        
        Raises
        ------
        ValueError
            If any required parameter is None or invalid.
        """
        if controller_id is None or controller_id == "":
            raise ValueError("controller_id must be a non-empty string")
        if params is None:
            raise ValueError("params must not be None")
        if network_state is None:
            raise ValueError("network_state must not be None")
        if actuator_bounds is None:
            raise ValueError("actuator_bounds must not be None")
        if sensitivities is None:
            raise ValueError("sensitivities must not be None")
        
        self.controller_id = controller_id
        self.params = params
        self.network_state = network_state
        self.actuator_bounds = actuator_bounds
        self.sensitivities = sensitivities
        
        # Initialise MIQP solver
        self.solver = MIQPSolver(
            verbose=params.solver_verbose,
            time_limit_s=60.0,
            mip_gap=1e-6,
        )
        
        # Initialise iteration counter
        self.iteration = 0

        # Initialise control variables (to be set by subclass)
        self._u_current: Optional[NDArray[np.float64]] = None
        self._n_continuous: int = 0
        self._n_integer: int = 0
        self._integer_indices: List[int] = []
        # Slacks of the extra MIQP rows of the last step (2026-11-20).
        self._last_extra_slack: NDArray[np.float64] = np.zeros(0)

        # ---- Caches populated lazily in step() / initialise() ----
        # Expanded per-DER H (shape n_out × n_controls).  Tracked by the
        # identity of the bus-level H it was built from so we can reuse it
        # as long as SensitivityUpdater mutates the base matrix in place.
        self._H_der_cache: Optional[NDArray[np.float64]] = None
        self._H_der_cache_base_id: Optional[int] = None
        # Pre-computed per-variable weight vectors (None when no DER mapping).
        self._g_w_vector_cache: Optional[NDArray[np.float64]] = None
        self._g_u_vector_cache: Optional[NDArray[np.float64]] = None
        # Vectorised continuous/integer index arrays for the step loop.
        self._cont_idx_arr: Optional[NDArray[np.int64]] = None
        self._int_idx_arr: Optional[NDArray[np.int64]] = None
        # (alpha_vec removed: step-size is absorbed into per-actuator g_w)
        # Online adaptive g_w (paper Eq. 16, sign-only rule).  None unless
        # ``params.adapt_g_w_classes`` is non-empty and the subclass
        # exposes matching actuator-class indices.
        self._g_w_adapter: Optional[GwAdapter] = None
    
    @property
    def u_current(self) -> NDArray[np.float64]:
        """Get current control variable values."""
        if self._u_current is None:
            raise RuntimeError(
                "Controller not initialised. Call initialise() first."
            )
        return self._u_current.copy()
    
    @property
    def n_continuous(self) -> int:
        """Number of continuous control variables."""
        return self._n_continuous
    
    @property
    def n_integer(self) -> int:
        """Number of integer control variables."""
        return self._n_integer
    
    @property
    def n_controls(self) -> int:
        """Total number of control variables."""
        return self._n_continuous + self._n_integer
    
    def initialise(self, measurement: Measurement) -> None:
        """
        Initialise the controller from the current system state.

        This method must be called before the first call to step().
        It extracts initial control variable values from measurements
        and sets up the internal state.

        Parameters
        ----------
        measurement : Measurement
            Current system measurements.

        Raises
        ------
        ValueError
            If the measurement is incompatible with the controller.
        """
        # Extract initial control values from measurement
        u_init = self._extract_control_values(measurement)

        # Set internal state
        self._u_current = u_init.copy()
        self.iteration = measurement.iteration

        # Set dimensions (to be defined by subclass in _get_control_structure)
        self._n_continuous, self._n_integer, self._integer_indices = \
            self._get_control_structure()

        # Integer switching logic
        self._int_cooldown = self.params.int_cooldown
        self._int_max_step = self.params.int_max_step
        self._int_lock_until: dict[int, int] = {}   # idx -> iteration when lock expires

        # Wall-clock cooldown for OLTC integer variables only.
        # Activated when params.int_cooldown_s > 0 AND the caller threads
        # ``sim_time_s`` into ``step()``.  Gated on the OLTC-only index
        # set returned by ``_get_oltc_integer_indices`` so that shunt
        # switching cadence (governed by ``int_cooldown`` in iterations)
        # is unaffected.
        self._int_cooldown_s: float = float(self.params.int_cooldown_s)
        self._int_lock_until_time_s: dict[int, float] = {}
        self._oltc_int_indices: set[int] = {
            int(i) for i in self._get_oltc_integer_indices()
        }
        self._sim_time_warned: bool = False

        # ---- Vectorised continuous/integer index arrays for step() ----
        # Used to replace `for i in range(n_controls): if i in integer_indices`
        # Python loops with pure numpy indexing.
        n_total = self._n_continuous + self._n_integer
        mask = np.ones(n_total, dtype=bool)
        if self._integer_indices:
            mask[list(self._integer_indices)] = False
        self._cont_idx_arr = np.flatnonzero(mask).astype(np.int64)
        self._int_idx_arr = np.asarray(
            self._integer_indices, dtype=np.int64,
        )
        # (alpha_vec removed: step-size is now absorbed into per-actuator g_w)

        # ---- Precompute per-variable MIQP weight vectors ----
        # When a DER mapping with per-DER weights is active, both g_w and
        # g_u get scaled per-DER.  All inputs are static for the life of
        # the controller, so we compute once here instead of rebuilding
        # the arrays on every step.
        self._g_w_vector_cache, self._g_u_vector_cache = \
            self._compute_per_variable_weights()

        # ---- Build the adaptive g_w adapter, if requested ----
        # Must happen after the per-variable weight cache so the adapter
        # initial state matches whatever the MIQP would otherwise see on
        # the first step.
        self._init_g_w_adapter()

        # Expanded H cache is invalidated on re-init (new operating point).
        self._H_der_cache = None
        self._H_der_cache_base_id = None

        # g_z semantics (enforced in the MIQP solver):
        #   g_z = 0  → hard output constraints (no slack variable z)
        #   g_z > 0  → soft output constraints (z penalised by z^T G_z z)
        # Use g_z > 0 for transient robustness when the problem may be
        # temporarily infeasible (e.g., after large disturbances).

    def update_g_z(self, g_z: Union[float, NDArray[np.float64]]) -> None:
        """Replace g_z in the OFO parameters (e.g. for g_z warmup).

        Creates a new frozen OFOParameters instance with the updated g_z.
        """
        import dataclasses
        self.params = dataclasses.replace(self.params, g_z=g_z)

    def hold_oltcs(self, n_iterations: int) -> None:
        """Hold every OLTC integer at its present position for the next
        ``n_iterations`` calls of :meth:`step`, starting with the next one.

        Uses the iteration lock of :attr:`OFOParameters.int_cooldown`
        (``_int_lock_until``): a lock that already runs longer is kept, a
        shorter one is extended.  Shunt integers and continuous actuators
        are not affected.  ``n_iterations <= 0`` does nothing.

        Used by the cascade runner when a TS bank commit is announced to
        this STS (``sts_coupler_hold_after_bank``): the STS measurement of
        that instant predates the switch.
        """
        if self._u_current is None:
            raise RuntimeError(
                "Controller not initialised. Call initialise() first."
            )
        if n_iterations <= 0:
            return
        until = self.iteration + int(n_iterations)
        for idx in self._oltc_int_indices:
            self._int_lock_until[idx] = max(
                self._int_lock_until.get(idx, until), until
            )

    def step(
        self,
        measurement: Measurement,
        *,
        sim_time_s: Optional[float] = None,
    ) -> ControllerOutput:
        """
        Execute one OFO iteration.

        This method performs the core OFO update:
            1. Extract current outputs y^k from measurements
            2. Compute objective gradient ∇f
            3. Compute sensitivity matrix H
            4. Build and solve MIQP problem
            5. Apply update: u^{k+1} = u^k + σ^k

        Parameters
        ----------
        measurement : Measurement
            Current system measurements at iteration k.
        sim_time_s : float, optional
            Wall-clock simulation time at which this step is taken
            (seconds since simulation start).  Required to activate the
            wall-clock OLTC cooldown configured via
            :attr:`OFOParameters.int_cooldown_s`.  When ``None`` and the
            cooldown is configured, a one-time warning is emitted and
            only the iteration-based cooldown is enforced.

        Returns
        -------
        ControllerOutput
            Results of this iteration including new setpoints.

        Raises
        ------
        RuntimeError
            If the controller is not initialised or the solver fails.
        ValueError
            If the measurement is incompatible.
        """
        if self._u_current is None:
            raise RuntimeError(
                "Controller not initialised. Call initialise() first."
            )

        if (
            self._int_cooldown_s > 0.0
            and sim_time_s is None
            and not self._sim_time_warned
            and self._oltc_int_indices
        ):
            import warnings
            warnings.warn(
                f"[{self.controller_id}] int_cooldown_s={self._int_cooldown_s} "
                f"is configured but step() was called without sim_time_s; "
                f"wall-clock OLTC cooldown is inactive for this controller.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._sim_time_warned = True
        
        # Step 1: Extract current outputs from measurements
        y_current = self._extract_outputs(measurement)
        
        # Step 2: Get current actuator P values for capability calculation and current Q_TSO_DSO values
        der_p_current = self._extract_der_active_power(measurement)
        tso_dso_interface_q_current = self._extract_trafo_reactive_power(measurement)
        
        # Step 3: Compute input bounds (operating-point-dependent)
        u_lower, u_upper = self._compute_input_bounds(tso_dso_interface_q_current, der_p_current)

        # Step 3b: Integer variables may change by at most ±N per iteration.
        # This prevents multi-step jumps (e.g. OLTC jumping 5 taps at once).
        # Standard value is 1, but can be increased via params.int_max_step.
        for idx in self._integer_indices:
            u_lower[idx] = max(u_lower[idx], self._u_current[idx] - self._int_max_step)
            u_upper[idx] = min(u_upper[idx], self._u_current[idx] + self._int_max_step)

        # Step 3c: Enforce integer cooldown — lock recently-switched integers
        for idx in self._integer_indices:
            if idx in self._int_lock_until and self.iteration < self._int_lock_until[idx]:
                u_lower[idx] = self._u_current[idx]
                u_upper[idx] = self._u_current[idx]

        # Step 3d: Wall-clock OLTC cooldown — pin OLTC bounds to the
        # current value while the per-OLTC simulation-time lock has not
        # elapsed.  Layered on top of (3b)/(3c); does not relax the
        # iteration-based lock that also applies to shunts.
        if (
            sim_time_s is not None
            and self._int_cooldown_s > 0.0
            and self._oltc_int_indices
        ):
            for idx in self._oltc_int_indices:
                lock_until = self._int_lock_until_time_s.get(idx)
                if lock_until is not None and sim_time_s < lock_until:
                    u_lower[idx] = self._u_current[idx]
                    u_upper[idx] = self._u_current[idx]

        # Step 4: Get output bounds
        y_lower, y_upper = self._get_output_limits()
        
        # Step 5: Compute objective gradient
        grad_f = self._compute_objective_gradient(measurement)
        # Step 5b: The objective itself at the same point (diagnostic only;
        # reads state, writes none, so the step is unchanged).
        objective_terms = self.objective_terms(measurement)

        # Step 6: Build sensitivity matrix H
        #   _build_sensitivity_matrix returns the bus-level H (full rank).
        #   If a DER mapping is active, expand to per-DER via H_bus @ E.
        #   The expansion result is cached across steps as long as the
        #   bus-level matrix identity does not change (see
        #   _expand_H_to_der_level).
        H_bus = self._build_sensitivity_matrix()
        H = self._expand_H_to_der_level(H_bus)

        # Step 6b: Per-variable weight vectors are computed once in
        # initialise() and stored on the instance — just fetch them.
        g_w_vector, g_u_vector = self._get_per_variable_weights()

        # Step 6c: Optional extra soft output rows (2026-11-20, e.g. the STS
        #   supply hold of :class:`DSOController`).  ``None`` (the default)
        #   passes H, y and the limits unchanged, so the problem is the same
        #   as before.  The extra rows enter only the MIQP: y_predicted and
        #   z_slack below keep the controller's own output layout.
        n_out_base = len(y_current)
        H_prob, y_prob = H, y_current
        y_lower_prob, y_upper_prob = y_lower, y_upper
        g_z_prob = self.params.g_z
        extra_rows = self._extra_output_rows(measurement, H, y_current)
        if extra_rows is not None:
            h_x, y_x, lo_x, hi_x, gz_x = extra_rows
            H_prob = np.vstack([H, np.atleast_2d(h_x)])
            y_prob = np.concatenate([y_current, np.atleast_1d(y_x)])
            y_lower_prob = np.concatenate([y_lower, np.atleast_1d(lo_x)])
            y_upper_prob = np.concatenate([y_upper, np.atleast_1d(hi_x)])
            gz_base = np.broadcast_to(
                np.asarray(self.params.g_z, dtype=np.float64), (n_out_base,))
            gz_x = np.atleast_1d(np.asarray(gz_x, dtype=np.float64))
            if not np.any(gz_base > 0.0):
                # The solver makes every row soft as soon as one slack
                # weight is positive.  With hard own rows, the extra rows
                # stay hard as well (weight 0), so the own rows are not
                # softened by them.
                gz_x = np.zeros_like(gz_x)
            g_z_prob = np.concatenate([gz_base, gz_x])

        # Step 7: Build and solve MIQP problem
        #   alpha scales continuous variables only; discrete actuators
        #   use alpha=1 (they cannot move "a fraction of a step").
        alpha = self.params.alpha
        problem = build_miqp_problem(
            alpha=alpha,
            u_current=self._u_current,
            y_current=y_prob,
            H=H_prob,
            grad_f=grad_f,
            u_lower=u_lower,
            u_upper=u_upper,
            y_lower=y_lower_prob,
            y_upper=y_upper_prob,
            g_w=self.params.g_w,
            g_u=self.params.g_u,
            g_z=g_z_prob,
            integer_indices=self._integer_indices,
            g_w_vector=g_w_vector,
            g_u_vector=g_u_vector,
        )

        result = self.solver.solve(problem)
        # Slack of the extra rows (empty without them), kept apart from the
        # controller's own output slacks.
        self._last_extra_slack = (
            np.asarray(result.z, dtype=np.float64)[n_out_base:].copy()
            if extra_rows is not None and result.z is not None
            else np.zeros(0)
        )

        if not result.is_feasible:
            raise RuntimeError(
                f"MIQP solver failed at iteration {self.iteration}: "
                f"{result.status}"
            )

        # Step 8: Reassemble sigma in original (unreordered) variable
        # order using the precomputed continuous/integer index arrays.
        # Replaces three Python `for i in range(n_controls): if i in
        # self._integer_indices` loops, which were O(n_controls × n_int)
        # and dominated the per-step cost after the per-DER refactor.
        cont_idx = self._cont_idx_arr
        int_idx = self._int_idx_arr

        sigma = np.zeros(self.n_controls, dtype=np.float64)
        sigma[cont_idx] = alpha * result.w_continuous
        if int_idx.size > 0:
            sigma[int_idx] = result.w_integer.astype(np.float64)

        # Step 8b: Adapt ``g_w`` for the next MIQP build using the just-
        # solved step and the gradient at (u_k, y_k).  The sign rule
        # (paper Eq. 16) ignores α, so feeding ``sigma`` is equivalent
        # to feeding the raw QP ``w``.  See ``controller.g_w_adapter``
        # for the rule and its derivation.
        if self._g_w_adapter is not None:
            self._g_w_adapter.update(grad_f, sigma)

        # Step 9: OFO update.
        #   Continuous: u_new = u + α·w   (alpha controls step size)
        #   Discrete:   u_new = u + w     (full step, cannot move fractionally)
        u_new = self._u_current + sigma
        if int_idx.size > 0:
            # Note: u_new[int_idx] = np.round(u_new[int_idx]) is the
            # correct in-place write — fancy-indexed assignment writes
            # back, while np.round(..., out=u_new[int_idx]) would write
            # into a temporary copy.
            u_new[int_idx] = np.round(u_new[int_idx])

        # Step 10: Predict new outputs.
        #   Δy ≈ H · σ
        y_predicted = y_current + H @ sigma

        # Step 11: Cooldown bookkeeping for integer switches.
        if int_idx.size > 0:
            switched = u_new[int_idx] != self._u_current[int_idx]
            wallclock_active = (
                sim_time_s is not None
                and self._int_cooldown_s > 0.0
                and bool(self._oltc_int_indices)
            )
            for j in np.flatnonzero(switched):
                idx = int(int_idx[j])
                self._int_lock_until[idx] = (
                    self.iteration + 1 + self._int_cooldown
                )
                if wallclock_active and idx in self._oltc_int_indices:
                    self._int_lock_until_time_s[idx] = (
                        sim_time_s + self._int_cooldown_s
                    )

        self._u_current = u_new.copy()
        self.iteration += 1

        # Step 12: Continuous and integer slices in original order.
        u_continuous = u_new[cont_idx].copy()
        if int_idx.size > 0:
            u_integer = u_new[int_idx].astype(np.int64)
        else:
            u_integer = np.array([], dtype=np.int64)

        return ControllerOutput(
            iteration=self.iteration,
            u_new=u_new,
            u_continuous=u_continuous,
            u_integer=u_integer,
            y_predicted=y_predicted,
            sigma=sigma,
            z_slack=(result.z if extra_rows is None or result.z is None
                     else np.asarray(result.z)[:n_out_base]),
            objective_value=result.objective_value,
            solver_status=result.status,
            solve_time_s=result.solve_time_s,
            objective_terms=objective_terms,
        )

    def _extra_output_rows(
        self,
        measurement: Measurement,
        H: NDArray[np.float64],
        y_current: NDArray[np.float64],
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64],
                        NDArray[np.float64], NDArray[np.float64],
                        NDArray[np.float64]]]:
        """Extra soft output rows for this step's MIQP (2026-11-20).

        Returns ``None`` (no extra row, the default) or a tuple
        ``(h, y, y_lower, y_upper, g_z)``: ``h`` has one row per extra output
        over the controller's own ``u``, the other four one entry each.  The
        rows are appended to ``H``, ``y`` and the limits and get their own
        slack weights.  Subclasses override this; the base class adds none.
        """
        return None

    def reset(self) -> None:
        """
        Reset the controller to uninitialised state.

        After calling reset(), initialise() must be called before step().
        """
        self._u_current = None
        self.iteration = 0
    
    # =========================================================================
    # Abstract methods to be implemented by subclasses
    # =========================================================================
    
    @abstractmethod
    def _get_control_structure(self) -> Tuple[int, int, List[int]]:
        """
        Define the structure of control variables.
        
        Returns
        -------
        n_continuous : int
            Number of continuous control variables.
        n_integer : int
            Number of integer control variables.
        integer_indices : List[int]
            Indices of integer variables in the combined control vector.
        """
        pass
    
    @abstractmethod
    def _extract_control_values(
        self,
        measurement: Measurement,
    ) -> NDArray[np.float64]:
        """
        Extract current control variable values from measurements.
        
        Parameters
        ----------
        measurement : Measurement
            Current system measurements.
        
        Returns
        -------
        u : NDArray[np.float64]
            Current control variable values.
        """
        pass
    
    @abstractmethod
    def _extract_outputs(
        self,
        measurement: Measurement,
    ) -> NDArray[np.float64]:
        """
        Extract current output values from measurements.
        
        Parameters
        ----------
        measurement : Measurement
            Current system measurements.
        
        Returns
        -------
        y : NDArray[np.float64]
            Current output values (voltages, currents, Q flows).
        """
        pass
    
    @abstractmethod
    def _extract_der_active_power(
        self,
        measurement: Measurement,
    ) -> NDArray[np.float64]:
        """
        Extract current DER active power outputs for capability calculation.
        
        Parameters
        ----------
        measurement : Measurement
            Current system measurements.
        
        Returns
        -------
        p_der : NDArray[np.float64]
            DER active power outputs in MW.
        """
        pass

    @abstractmethod
    def _extract_trafo_reactive_power(
        self,
        measurement: Measurement,
    ) -> NDArray[np.float64]:
        """
        Extract current trafo ractive power flow for capability calculation.

        Parameters
        ----------
        measurement : Measurement
            Current system measurements.

        Returns
        -------
        q_tso_dso : NDArray[np.float64]
            Trafo reactive power flows in Mvar.
        """
        pass

    
    @abstractmethod
    def _compute_input_bounds(
        self,
        tso_dso_interface_q_current: NDArray[np.float64],
        der_p_current: NDArray[np.float64],
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Compute operating-point-dependent input bounds.
        
        Parameters
        ----------
        der_p_current : NDArray[np.float64]
            Current DER active power outputs in MW.
        
        Returns
        -------
        u_lower : NDArray[np.float64]
            Lower bounds on control variables.
        u_upper : NDArray[np.float64]
            Upper bounds on control variables.
        """
        pass
    
    @abstractmethod
    def _get_output_limits(self) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Get output constraint limits (voltage bands, current limits).
        
        Returns
        -------
        y_lower : NDArray[np.float64]
            Lower bounds on outputs.
        y_upper : NDArray[np.float64]
            Upper bounds on outputs.
        """
        pass
    
    @abstractmethod
    def _compute_objective_gradient(
        self,
        measurement: Measurement,
    ) -> NDArray[np.float64]:
        """
        Compute the objective function gradient ∇f.
        
        This is problem-specific and differs between TSO and DSO controllers.
        
        Parameters
        ----------
        measurement : Measurement
            Current system measurements.
        
        Returns
        -------
        grad_f : NDArray[np.float64]
            Objective gradient vector.
        """
        pass

    def objective_terms(
        self,
        measurement: Measurement,
    ) -> Optional[Dict[str, float]]:
        """Plant-level objective Φ(y^k, u^k), one entry per term.

        Diagnostic counterpart of :meth:`_compute_objective_gradient`:
        the same terms, weights and measurement, evaluated as values.  The
        step QP optimum (``ControllerOutput.objective_value``) is the
        predicted change of the local model; whether the closed loop
        actually lowers the cost is read from Φ.  Must not modify state.

        The base controller defines no Φ and returns ``None``.
        """
        return None

    def _usage_cost(self) -> float:
        """Regularisation term ``Σ_i g_u,i · u_i²`` of Φ.

        Its gradient ``2·g_u·u`` is the term :func:`build_miqp_problem`
        adds to ``grad_f``; same weight vector as the MIQP build.
        """
        _, g_u_vector = self._get_per_variable_weights()
        g_u = (
            np.asarray(g_u_vector, dtype=np.float64)
            if g_u_vector is not None
            else np.broadcast_to(
                np.asarray(self.params.g_u, dtype=np.float64),
                self._u_current.shape,
            )
        )
        return float(np.sum(g_u * self._u_current ** 2))

    @abstractmethod
    def _build_sensitivity_matrix(self) -> NDArray[np.float64]:
        """
        Build the bus-level input-output sensitivity matrix H_bus.

        Uses the JacobianSensitivities instance to compute dy/du.
        DER columns correspond to **unique buses** (one column per bus),
        ensuring full column rank.

        Returns
        -------
        H_bus : NDArray[np.float64]
            Bus-level sensitivity matrix of shape
            ``(n_outputs, n_controls_bus)``.
        """
        pass

    # ------------------------------------------------------------------
    #  Per-DER expansion and weight construction
    # ------------------------------------------------------------------

    def _get_der_mapping(self) -> Optional[DERMapping]:
        """
        Return the DER mapping from the subclass config, if any.

        Subclasses should override this if they support per-DER
        modelling.  The default returns ``None`` (bus-level).
        """
        return None

    def _get_n_der_bus(self) -> int:
        """
        Return the number of DER-related columns in H_bus.

        Subclasses must override this to return the count of unique
        DER bus columns that precede other actuator columns in H.
        """
        raise NotImplementedError

    def _expand_H_to_der_level(
        self, H_bus: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Expand H_bus to per-DER columns via the incidence matrix E.

        If no DER mapping is active, returns H_bus unchanged.

        The factorisation is:
            H_der[:, :n_der] = H_bus[:, :n_bus_der] @ E
            H_der[:, n_der:] = H_bus[:, n_bus_der:]   (non-DER cols)

        A cache of the expanded matrix is kept and reused across steps
        as long as the **identity** of the bus-level matrix does not
        change.  The ``SensitivityUpdater`` mutates ``_H_current`` in
        place on every step (only a scalar column rescaling for shunts)
        and returns the same ndarray, so identity-based invalidation is
        sufficient: the cached per-DER expansion is automatically reused
        until ``invalidate_sensitivity_cache()`` clears it.

        Parameters
        ----------
        H_bus : NDArray[np.float64]
            Bus-level sensitivity matrix with shape
            ``(n_outputs, n_controls_bus)``.

        Returns
        -------
        H : NDArray[np.float64]
            Sensitivity matrix with shape ``(n_outputs, n_controls)``.
            If a DER mapping is active, ``n_controls > n_controls_bus``
            because each bus with multiple DERs gets expanded.
        """
        mapping = self._get_der_mapping()
        if mapping is None:
            return H_bus

        base_id = id(H_bus)
        if (
            self._H_der_cache is not None
            and self._H_der_cache_base_id == base_id
        ):
            # Overwrite the DER block from the (possibly rescaled)
            # H_bus[:, :n_bus_der] @ E and the rest block from
            # H_bus[:, n_bus_der:], without allocating a new matrix.
            n_bus_der = mapping.n_unique_bus
            n_der = mapping.n_der
            E = mapping.E
            np.matmul(
                H_bus[:, :n_bus_der], E,
                out=self._H_der_cache[:, :n_der],
            )
            self._H_der_cache[:, n_der:] = H_bus[:, n_bus_der:]
            return self._H_der_cache

        # First-time (or post-invalidation) build.
        n_bus_der = mapping.n_unique_bus
        E = mapping.E
        H_bus_der = H_bus[:, :n_bus_der]
        H_bus_rest = H_bus[:, n_bus_der:]
        H_der_part = H_bus_der @ E
        H = np.hstack([H_der_part, H_bus_rest])
        self._H_der_cache = H
        self._H_der_cache_base_id = base_id
        return H

    def _compute_per_variable_weights(
        self,
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """
        Compute per-variable MIQP weight vectors **once** at init time.

        When a DER mapping with non-uniform weights is active, this
        constructs ``g_w_vector`` and ``g_u_vector`` arrays where the
        first ``n_der`` entries are scaled by the per-DER weights and
        the remaining entries use the scalar defaults.

        All inputs (``self.params.g_w``, ``self.params.g_u``,
        ``mapping.weights``) are static for the life of the controller,
        so this function is called from ``initialise()`` and the result
        is cached on ``self._g_w_vector_cache`` /
        ``self._g_u_vector_cache``.  ``step()`` then reads the cached
        refs via ``_get_per_variable_weights()`` instead of rebuilding
        the arrays on every iteration.

        Returns
        -------
        g_w_vector : NDArray or None
            Per-variable change weights, or None for uniform.
        g_u_vector : NDArray or None
            Per-variable usage weights, or None for uniform.
        """
        mapping = self._get_der_mapping()
        if mapping is None:
            return None, None

        n_total = self.n_controls
        n_der = mapping.n_der

        # Extract base scalar values from params (handle Union types)
        g_w_scalar = np.asarray(self.params.g_w)
        if g_w_scalar.ndim == 0:
            g_w_base = float(g_w_scalar)
        else:
            # g_w is already an array or matrix; use mean of diagonal
            # as base for DER weight scaling
            if g_w_scalar.ndim == 2:
                g_w_base = float(np.mean(np.diag(g_w_scalar)[:n_der]))
            else:
                g_w_base = float(np.mean(g_w_scalar[:n_der]))

        g_u_scalar = np.asarray(self.params.g_u)
        if g_u_scalar.ndim == 0:
            g_u_base = float(g_u_scalar)
        else:
            g_u_base = float(np.mean(g_u_scalar[:n_der]))

        # Build g_w per variable: DER entries scaled by per-DER weights
        g_w_vec = np.broadcast_to(
            np.asarray(self.params.g_w, dtype=np.float64),
            (n_total,),
        ).copy()
        g_w_vec[:n_der] = g_w_base * mapping.weights

        # Build g_u per variable: same treatment
        g_u_vec = np.broadcast_to(
            np.asarray(self.params.g_u, dtype=np.float64),
            (n_total,),
        ).copy()
        g_u_vec[:n_der] = g_u_base * mapping.weights

        return g_w_vec, g_u_vec

    def _get_per_variable_weights(
        self,
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Return the per-variable weight vectors, preferring the live
        adapter state when adaptive ``g_w`` is enabled.

        When :attr:`_g_w_adapter` is active, its read-only ``g_w_live``
        view is returned as the change-weight vector; the regularisation
        cache ``_g_u_vector_cache`` is unaffected.  When the adapter is
        not active, the static caches populated in :meth:`initialise`
        are returned (which may be ``None`` when no DER mapping is in
        play).
        """
        if self._g_w_adapter is not None:
            # Return a writable copy: ``build_miqp_problem`` may call
            # ``np.asarray`` on this and assemble it into ``G_w`` without
            # mutating it, but cvxpy / numpy occasionally do in-place
            # work on diagonal-from-vector constructions.  A fresh copy
            # also keeps the adapter state private from the solver path.
            return (
                np.asarray(self._g_w_adapter.g_w_live).copy(),
                self._g_u_vector_cache,
            )
        return self._g_w_vector_cache, self._g_u_vector_cache

    # ------------------------------------------------------------------
    #  Adaptive g_w (paper Eq. 16, sign-only rule)
    # ------------------------------------------------------------------

    def _actuator_class_indices(self) -> Dict[str, NDArray[np.int64]]:
        """Return per-actuator-class indices into the ``(n_total,)``
        control vector for adaptive ``g_w``.

        Subclasses that participate in adaptive ``g_w`` override this to
        expose their layout, for example ``{"der": [0..n_der), "pcc":
        [n_der..n_der+n_pcc), "tso_oltc": [...], ...}``.

        The default returns an empty dict, which keeps adaptation a
        no-op even if the operator switches it on for a controller that
        has not yet been wired up.
        """
        return {}

    def _get_oltc_integer_indices(self) -> List[int]:
        """Return the subset of ``_integer_indices`` that correspond to
        OLTC tap positions (i.e. discrete actuators governed by the
        wall-clock :attr:`OFOParameters.int_cooldown_s` lock).

        Subclasses with OLTC tap controls override this to return the
        OLTC slice of their integer block — typically the contiguous
        range immediately preceding the shunt slice (TSO ordering
        ``[Q_DER | Q_PCC | V_gen | s_OLTC | s_shunt]``, DSO ordering
        ``[Q_DER | s_OLTC | s_shunt]``).  Returning ``[]`` (the default)
        disables the wall-clock cooldown for any subclass that does not
        manage OLTCs, while leaving the iteration-based ``int_cooldown``
        lock intact for every integer variable.
        """
        return []

    def _build_per_variable_g_w_init(self) -> NDArray[np.float64]:
        """Materialise a per-variable initial ``g_w`` vector for the
        adapter.

        Prefers the cached ``_g_w_vector_cache`` (built from the DER
        mapping with per-DER weighting in :meth:`initialise`).  Falls
        back to broadcasting :attr:`OFOParameters.g_w` to ``(n_total,)``
        when no DER mapping is active.  Off-diagonal entries of a 2-D
        ``params.g_w`` are dropped: the adapter operates on the diagonal
        only, consistent with paper Section 3.1's "diagonal formulation".
        """
        if self._g_w_vector_cache is not None:
            return self._g_w_vector_cache.astype(np.float64).copy()
        n_total = self.n_controls
        g_w_arr = np.asarray(self.params.g_w, dtype=np.float64)
        if g_w_arr.ndim == 0:
            return np.full(n_total, float(g_w_arr), dtype=np.float64)
        if g_w_arr.ndim == 1:
            if g_w_arr.shape != (n_total,):
                raise ValueError(
                    f"params.g_w 1-D length {g_w_arr.shape[0]} does not "
                    f"match n_total {n_total}"
                )
            return g_w_arr.copy()
        if g_w_arr.ndim == 2:
            if g_w_arr.shape != (n_total, n_total):
                raise ValueError(
                    f"params.g_w 2-D shape {g_w_arr.shape} does not "
                    f"match ({n_total}, {n_total})"
                )
            return np.diag(g_w_arr).astype(np.float64).copy()
        raise ValueError(
            f"params.g_w has unsupported ndim={g_w_arr.ndim}"
        )

    def adapter_summary(self) -> Optional[Dict[str, NDArray[np.float64]]]:
        """Per-actuator-class slice of the adapted ``g_w`` vector.

        Returns ``None`` when no adapter is active (either because
        ``params.adapt_g_w_classes`` was empty or because the subclass
        exposed no matching class indices).  Otherwise returns a dict
        ``{class_name: g_w_live[idx]}`` (a plain ``np.ndarray`` copy
        per class) for every adapted class in iteration order — useful
        for compact per-step debug prints showing min/max/spread.
        """
        if self._g_w_adapter is None:
            return None
        cls_idx = self._actuator_class_indices()
        if not cls_idx:
            return None
        live = self._g_w_adapter.g_w_live
        out: Dict[str, NDArray[np.float64]] = {}
        for name, idx in cls_idx.items():
            if name not in self.params.adapt_g_w_classes:
                continue
            if len(idx) == 0:
                continue
            out[name] = np.asarray(live[idx], dtype=np.float64).copy()
        return out if out else None

    def _init_g_w_adapter(self) -> None:
        """Build :attr:`_g_w_adapter` from ``params.adapt_g_w_classes``
        and the subclass-provided actuator-class index map.

        No-op when:
          * ``params.adapt_g_w_classes`` is empty (default),
          * the subclass returns an empty class-index map, or
          * none of the requested classes appear in the subclass's map
            (in which case the adapter would have an all-False mask and
            be wasteful to build).

        On success, the adapter starts from the same per-variable ``g_w``
        the static MIQP would have used, ensuring the first step is
        identical to the non-adaptive baseline.
        """
        self._g_w_adapter = None
        if not self.params.adapt_g_w_classes:
            return
        cls_idx = self._actuator_class_indices()
        if not cls_idx:
            return
        active = {
            name: idx for name, idx in cls_idx.items()
            if name in self.params.adapt_g_w_classes
        }
        if not active:
            return

        g_w_init = self._build_per_variable_g_w_init()
        flags = {name: True for name in active}
        self._g_w_adapter = make_adapter_from_class_indices(
            g_w_init=g_w_init,
            class_indices=active,
            adapt_flags=flags,
            metas=self.params.g_w_adapt_meta,
        )

    def get_bus_level_sensitivity(
        self,
    ) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]]]:
        """
        Return the bus-level sensitivity matrix and incidence matrix.

        This is intended for closed-loop stability / eigenvalue
        analysis, where full column rank of H is required.

        Returns
        -------
        H_bus : NDArray[np.float64]
            Bus-level sensitivity matrix (full column rank in the
            DER columns).
        E : NDArray[np.float64] or None
            DER-to-bus incidence matrix of shape
            ``(n_unique_bus, n_der)``, or ``None`` if no DER mapping
            is active.
        """
        H_bus = self._build_sensitivity_matrix()
        mapping = self._get_der_mapping()
        E = mapping.E if mapping is not None else None
        return H_bus, E

    # ------------------------------------------------------------------
    #  Curvature-based g_w preconditioning (Tier-2 gain selection)
    # ------------------------------------------------------------------

    def voltage_curvature_inputs(
        self,
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Return ``(H_v, g_v_vec)`` for closed-loop curvature analysis.

        ``H_v`` is the block of the *expanded* sensitivity matrix holding
        the voltage-tracking rows (``∂V/∂u``), shape ``(n_v, n_controls)``;
        ``g_v_vec`` is the per-bus voltage weight, shape ``(n_v,)`` (the
        bare ``g_v``; the gradient's factor 2 is absorbed by the QP's
        ``1/2``, matching ``M = H_v G_w^{-1} H_v^T diag(g_v)``).

        Subclasses with a voltage-tracking objective override this and
        slice the correct rows from their own output ordering.  The
        default returns ``None`` (no voltage curvature available), which
        makes the preconditioner a no-op for this controller.
        """
        return None

    def objective_curvature_inputs(
        self,
    ) -> Optional[Tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Return ``(H_y, g_y_vec)`` over **every weighted objective row**.

        :meth:`voltage_curvature_inputs` only exposes the voltage block, which
        is the governing curvature only when voltage tracking dominates the
        objective.  For a controller whose objective is dominated by another
        output — the DSO's interface-Q tracking, for instance — the voltage
        block is the *wrong* block, and preconditioning against it either
        mis-scales ``g_w`` or (as the DSO does today) declines to act at all.

        Stacking all weighted rows gives the curvature that actually governs
        the loop::

            M = H_y G_w^-1 H_y^T diag(g_y)

        The rank-1 decomposition of ``gw_precondition`` Eq. (3) is unchanged;
        only the definition of ``a_i`` widens.  This is the generalisation that
        module's docstring records as its documented next step.

        The default delegates to :meth:`voltage_curvature_inputs`, so
        controllers that have not overridden it keep their current behaviour
        exactly.
        """
        return self.voltage_curvature_inputs()

    def apply_preconditioned_g_w(
        self,
        g_w_vec: NDArray[np.float64],
    ) -> None:
        """Replace the proximal weights with a preconditioned per-variable
        vector (see :mod:`controller.gw_precondition`).

        The supplied vector is already the *final* per-variable ``g_w``
        the MIQP should use (curvature preconditioning operates on the
        expanded H columns, so any per-DER incidence weighting is already
        baked in).  It is therefore installed verbatim as both
        ``params.g_w`` and the per-variable cache — the DER-mapping
        rescaling of :meth:`_compute_per_variable_weights` is intentionally
        **not** re-applied (that would double-count the incidence weights).

        Must be called after :meth:`initialise`.  When adaptive ``g_w`` is
        enabled, the online adapter is rebuilt so it warm-starts from the
        preconditioned weights (Tier-2 sets the initial gain, Tier-3 adapts
        it online) — a coherent composition, not a conflict.

        Parameters
        ----------
        g_w_vec
            Per-variable proximal weights, shape ``(n_controls,)``,
            strictly positive.
        """
        import dataclasses

        if self._u_current is None:
            raise RuntimeError(
                "apply_preconditioned_g_w requires initialise() first."
            )
        g_w_vec = np.asarray(g_w_vec, dtype=np.float64)
        if g_w_vec.shape != (self.n_controls,):
            raise ValueError(
                f"g_w_vec shape {g_w_vec.shape} != ({self.n_controls},)"
            )
        if np.any(g_w_vec <= 0.0):
            raise ValueError("preconditioned g_w must be strictly positive")

        self.params = dataclasses.replace(self.params, g_w=g_w_vec.copy())
        # Install verbatim (do NOT re-apply DER-incidence weighting).
        self._g_w_vector_cache = g_w_vec.copy()
        # Rebuild the online adapter (if any) so it warm-starts here.
        self._init_g_w_adapter()
