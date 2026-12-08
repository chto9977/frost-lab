"""Steady-flow vapor-compression cycle. Internal calculations use SI units.

No user-interface code or time-dependent storage equations belong in this module.
Heat is positive into the refrigerant; shaft work is positive out.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import fsum, isfinite
from typing import Protocol

import numpy as np

# Map display labels to the fluid names CoolProp accepts.
FLUIDS = {
    "R718 · Water / steam": "Water",
    "R717 · Ammonia": "Ammonia",
    "R744 · Carbon dioxide": "CarbonDioxide",
    "R410A": "R410A",
    "R134a": "R134a",
    "R728 · Nitrogen": "Nitrogen",
    "R50 · Methane": "Methane",
    "R290 · Propane": "n-Propane",
    "R600a · Isobutane": "IsoButane",
    "R22": "R22",
    "R152a": "R152A",
    "R1234yf": "R1234yf",
}
ALLOWED_FLUIDS = tuple(FLUIDS.values())
# Use alternate starting temperatures for fluids outside the usual -10 to 40 °C range.
DEFAULT_SATURATION_TEMPERATURES = {
    "Water": (10.0, 40.0),
    "CarbonDioxide": (-10.0, 20.0),
    "Nitrogen": (-190.0, -175.0),
    "Methane": (-155.0, -135.0),
}
DEFAULT_PROPERTY_REFERENCE = {"Water", "Nitrogen", "Methane", "R410A"}
RATE_LABELS = {
    "mass_flow": "Mass flow rate",
    "cooling": "Evaporator cooling capacity",
    "power": "Compressor shaft work",
    "heat_rejection": "Condenser heat rejection",
}
# Rates have no convenience upper cap. Fluid-state limits come from the EOS.
LIMITS = {
    "eta": (0.0, 1.0),
    "superheat_k": (0.0, float("inf")),
    "subcooling_k": (0.0, float("inf")),
}
SATURATION_MARGIN_K = 0.5
MIN_TEMPERATURE_LIFT_K = 0.1
MIN_FLASH_TEMPERATURE_GAP_K = 0.05

class InputError(ValueError):
    """A user-correctable specification outside this model's domain."""

# Define the property calls shared by CoolProp and the test backend.
class PropertyBackend(Protocol):
    def props(self, output: str, key1: str, value1: float,
              key2: str, value2: float, fluid: str) -> float: ...
    def constant(self, name: str, fluid: str) -> float: ...

class CoolPropBackend:
    def __init__(self):
        import CoolProp
        import CoolProp.CoolProp as cp
        self.cp = cp
        self.version = CoolProp.__version__
        # Preserve the existing references. Cryogenic fluids and water
        # cannot use the 0 °C saturated-liquid IIR reference.
        for fluid in ALLOWED_FLUIDS:
            if fluid in DEFAULT_PROPERTY_REFERENCE:
                reference = "DEF"
            elif fluid == "CarbonDioxide":
                reference = "ASHRAE"
            else:
                reference = "IIR"
            cp.set_reference_state(fluid, reference)

    def props(self, output, key1, value1, key2, value2, fluid):
        return float(self.cp.PropsSI(output, key1, value1, key2, value2, fluid))

    def constant(self, name, fluid):
        return float(self.cp.PropsSI(name, fluid))

# Reuse the backend so that refrigerant reference states are initialized only once.
@lru_cache(maxsize=1)
def default_backend():
    return CoolPropBackend()

@dataclass(frozen=True)
# Store the operating choices passed from the app.
class CycleInput:
    fluid: str = "R134a"
    specification: str = "temperature"
    low_value: float = -10.0        # °C in temperature mode, kPa in pressure mode
    high_value: float = 40.0
    efficiency: float = 0.80
    superheat_k: float = 0.0
    subcooling_k: float = 0.0
    rate_mode: str = "mass_flow"
    rate_value: float = 0.03        # kg/s, kW cooling, or kW shaft input
    # Optional actual temperatures; when present, their offsets are derived.
    state1_temperature_c: float | None = None
    state3_temperature_c: float | None = None

@dataclass(frozen=True)
class FluidLimits:
    minimum_saturation_k: float
    maximum_saturation_k: float
    minimum_model_k: float
    maximum_model_k: float
    maximum_pressure_pa: float
    critical_k: float

    @property
    def saturation_c(self):
        return self.minimum_saturation_k - 273.15, self.maximum_saturation_k - 273.15

@lru_cache(maxsize=32)
def fluid_limits(fluid, backend=None):
    backend = backend or default_backend()
    tmin = backend.constant("Tmin", fluid)
    tmax = backend.constant("Tmax", fluid)
    triple = backend.constant("Ttriple", fluid)
    critical = backend.constant("Tcrit", fluid)
    pmax = backend.constant("pmax", fluid)
    # Stay inside both the liquid–vapor region and the property model's temperature limits.
    low = max(tmin, triple) + SATURATION_MARGIN_K
    high = min(tmax, critical) - SATURATION_MARGIN_K
    if not all(isfinite(x) for x in (low, high, tmin, tmax, pmax)) or low >= high:
        raise InputError("The selected refrigerant does not have a usable liquid–vapor range.")
    return FluidLimits(low, high, tmin, tmax, pmax, critical)

@dataclass(frozen=True)
class State:
    number: str
    location: str
    p: float
    t: float
    h: float
    s: float
    v: float
    quality: float | None
    phase: str

    # Convert the solver's SI properties to the units shown in the state table.
    def display(self):
        return {
            "State": self.number, "Location": self.location,
            "P (kPa)": self.p / 1000, "T (°C)": self.t - 273.15,
            "h (kJ kg⁻¹)": self.h / 1000, "s (kJ kg⁻¹ K⁻¹)": self.s / 1000,
            "v (m³ kg⁻¹)": self.v, "x (kg vapor / kg mixture)": self.quality,
            "Phase": self.phase,
        }

@dataclass(frozen=True)
class Transfer:
    name: str
    change: str
    delta_h: float
    q_in: float
    w_out: float
    mass_flow: float

    # Multiply specific heat and work by mass flow to obtain component power rates.
    def display(self):
        return {
            "Component": self.name, "States": self.change,
            "Δh (kJ kg⁻¹)": self.delta_h / 1000,
            "qᵢₙ (kJ kg⁻¹)": self.q_in / 1000,
            "wₒᵤₜ (kJ kg⁻¹)": self.w_out / 1000,
            "Q̇ᵢₙ (kW)": self.mass_flow * self.q_in / 1000,
            "Ẇₒᵤₜ (kW)": self.mass_flow * self.w_out / 1000,
        }

@dataclass(frozen=True)
class CycleResult:
    config: CycleInput
    states: tuple[State, ...]
    ideal_outlet: State
    transfers: tuple[Transfer, ...]
    mass_flow: float
    cooling_w: float
    power_w: float
    rejection_w: float
    cop: float
    energy_residual_w: float
    energy_error_percent: float
    component_residuals_w: tuple[float, ...]
    pressure_ratio: float
    evaporator_c: float
    condenser_c: float

    def as_dict(self):
        return asdict(self)

def _range(value, bounds, name, unit=""):
    low, high = bounds
    if not isfinite(value) or not low <= value <= high:
        raise InputError(
            f"{name} must be between {low:g} and {high:g} {unit}. "
            "Please revise this operating input."
        )

def _positive(value, name, unit=""):
    if not isfinite(value) or value <= 0:
        raise InputError(f"{name} must be a positive, finite value {unit}. Please revise this operating input.")

def validate_basic(config):
    if config.fluid not in ALLOWED_FLUIDS:
        raise InputError("Choose one of the four supported pure refrigerants.")
    if config.specification not in ("temperature", "pressure"):
        raise InputError("Choose saturation temperatures or pressures.")
    if config.rate_mode not in RATE_LABELS:
        raise InputError("Choose a supported operating requirement.")
    # Check each required numerical input before querying the property backend.
    for value in (
        config.low_value, config.high_value, config.efficiency,
        config.superheat_k, config.subcooling_k, config.rate_value,
    ):
        if not isfinite(value):
            raise InputError("Every operating input must be a finite number.")
    # Validate actual inlet and outlet temperatures when the user supplies them.
    for name, value in (("State 1", config.state1_temperature_c), ("State 3", config.state3_temperature_c)):
        if value is not None and (not isfinite(value) or value <= -273.15):
            raise InputError(f"{name} temperature must be finite and above absolute zero.")
    if not 0 < config.efficiency <= 1:
        raise InputError("Compressor efficiency must satisfy 0 < ηc ≤ 1.")
    if config.superheat_k < 0 or config.subcooling_k < 0:
        raise InputError("Superheat and subcooling must be nonnegative. Their upper limits depend on the operating temperatures.")
    unit = "kg s⁻¹" if config.rate_mode == "mass_flow" else "kW"
    _positive(config.rate_value, RATE_LABELS[config.rate_mode], unit)
    if config.specification == "temperature":
        if min(config.low_value, config.high_value) <= -273.15:
            raise InputError("Temperatures must be above absolute zero.")
        if config.high_value - config.low_value + 1e-10 < MIN_TEMPERATURE_LIFT_K:
            raise InputError("Keep the condensing saturation temperature at least 0.1 K above the evaporating temperature.")
    elif config.low_value <= 0 or config.high_value <= config.low_value:
        raise InputError("Pressures must be positive, with condenser pressure above evaporator pressure.")

def temperature_offsets(config, evaporator_c, condenser_c):
    """Resolve actual-temperature or offset inputs without changing pressures."""
    sh, sc = config.superheat_k, config.subcooling_k
    if config.state1_temperature_c is not None:
        sh = config.state1_temperature_c - evaporator_c
        if sh < -1e-8:
            raise InputError(
                f"State 1 must be vapor: T₁ must be at least the evaporating saturation temperature "
                f"({evaporator_c:.3g} °C). Raise T₁ or lower evaporator pressure."
            )
        sh = max(0.0, sh)  # Only roundoff at the saturation boundary is tolerated.
    if config.state3_temperature_c is not None:
        sc = condenser_c - config.state3_temperature_c
        if sc < -1e-8:
            raise InputError(
                f"State 3 must be liquid: T₃ must not exceed the condensing saturation temperature "
                f"({condenser_c:.3g} °C). Lower T₃ or raise condenser pressure."
            )
        sc = max(0.0, sc)
    return sh, sc

def saturation_temperatures(fluid, evaporator_kpa, condenser_kpa, backend=None):
    """Saturation temperatures for displaying actual-temperature input guidance."""
    backend = backend or default_backend()
    bounds = pressure_limits(fluid, backend)
    _range(evaporator_kpa, bounds["low"], "Evaporator pressure", "kPa")
    _range(condenser_kpa, bounds["high"], "Condenser pressure", "kPa")
    return (backend.props("T", "P", evaporator_kpa * 1000, "Q", 1, fluid) - 273.15,
            backend.props("T", "P", condenser_kpa * 1000, "Q", 0, fluid) - 273.15)

def pressure_limits(fluid, backend=None):
    backend = backend or default_backend()
    limits = fluid_limits(fluid, backend)
    temperatures = (limits.minimum_saturation_k, limits.maximum_saturation_k)
    # Convert the permitted temperature endpoints to pressure bounds for each side.
    return {
        side: tuple(backend.props("P", "T", t, "Q", quality, fluid) / 1000
                    for t in temperatures)
        for side, quality in (("low", 1), ("high", 0))
    }

def default_saturation_temperatures(fluid):
    return DEFAULT_SATURATION_TEMPERATURES.get(fluid, (-10.0, 40.0))

def saturation_pressures(fluid, evaporator_c=None, condenser_c=None, backend=None):
    backend = backend or default_backend()
    default_e, default_c = default_saturation_temperatures(fluid)
    te = default_e if evaporator_c is None else evaporator_c
    tc = default_c if condenser_c is None else condenser_c
    return (backend.props("P", "T", te + 273.15, "Q", 1, fluid) / 1000,
            backend.props("P", "T", tc + 273.15, "Q", 0, fluid) / 1000)

def _state(number, location, key1, value1, key2, value2, fluid, backend):
    if fluid == "R410A" and key1 == "P" and key2 in ("Hmass", "Smass"):
        # In the pseudo-pure model, use the same fixed-pressure quality
        # interpolation as CoolProp's P,Q state inside the bubble/dew envelope.
        # This also works with versions that cannot flash a blend with P,H or P,S.
        liquid = backend.props(key2, "P", value1, "Q", 0, fluid)
        vapor = backend.props(key2, "P", value1, "Q", 1, fluid)
        if liquid <= value2 <= vapor and vapor > liquid:
            key2, value2 = "Q", (value2 - liquid) / (vapor - liquid)

    def prop(output):
        return backend.props(output, key1, value1, key2, value2, fluid)
    # Resolve pressure and temperature first so out-of-range states can be rejected.
    p, t = prop("P"), prop("T")
    limits = fluid_limits(fluid, backend)
    label = location or "A plotted equilibrium state"
    if not limits.minimum_model_k <= t <= limits.maximum_model_k:
        raise InputError(
            f"{label} reaches {t - 273.15:.2f} °C, outside this refrigerant model's "
            f"{limits.minimum_model_k - 273.15:.2f} to {limits.maximum_model_k - 273.15:.2f} °C range. "
            "Reduce superheat or pressure lift, or increase compressor efficiency."
        )
    if not 0 < p <= limits.maximum_pressure_pa:
        raise InputError(f"{label} is outside the refrigerant model's pressure range.")
    # Read specific enthalpy, specific entropy, and density from the same property pair.
    h, s, rho = (prop(k) for k in ("Hmass", "Smass", "Dmass"))
    # Use vapor quality to label saturated and mixed states, and saturation temperature for single-phase states.
    x = prop("Q")
    quality = min(1.0, max(0.0, x)) if -1e-9 <= x <= 1 + 1e-9 else None
    if quality is not None:
        phase = ("Saturated liquid" if quality <= 1e-7 else
                 "Saturated vapor" if quality >= 1 - 1e-7 else "Liquid–vapor mixture")
    else:
        tsat = backend.props("T", "P", p, "Q", 0, fluid)
        phase = "Superheated vapor" if t > tsat else "Compressed liquid"
    if not all(isfinite(n) for n in (p, t, h, s, rho)) or rho <= 0:
        raise InputError("The property model returned an invalid state. Revise the operating inputs.")
    return State(str(number), location, p, t, h, s, 1 / rho, quality, phase)

def solve_cycle(config: CycleInput, backend=None) -> CycleResult:
    validate_basic(config)
    backend = backend or default_backend()
    try:
        limits = fluid_limits(config.fluid, backend)
        # Resolve the low and high pressure levels regardless of which input units were used.
        if config.specification == "temperature":
            te, tc = config.low_value, config.high_value
            _range(te, limits.saturation_c, "Evaporating saturation temperature", "°C")
            _range(tc, limits.saturation_c, "Condensing saturation temperature", "°C")
            # Use dew at the compressor inlet and bubble at the condenser
            # outlet. These coincide for pure fluids and differ for R410A.
            pe_kpa, pc_kpa = saturation_pressures(config.fluid, te, tc, backend)
            pe, pc = pe_kpa * 1000, pc_kpa * 1000
        else:
            bounds = pressure_limits(config.fluid, backend)
            _range(config.low_value, bounds["low"], "Evaporator pressure", "kPa")
            _range(config.high_value, bounds["high"], "Condenser pressure", "kPa")
            pe, pc = config.low_value * 1000, config.high_value * 1000
            te, tc = saturation_temperatures(config.fluid, config.low_value, config.high_value, backend)
            _range(te, limits.saturation_c, "Equivalent evaporating temperature", "°C")
            _range(tc, limits.saturation_c, "Equivalent condensing temperature", "°C")
        if tc - te + 1e-10 < MIN_TEMPERATURE_LIFT_K:
            raise InputError("Choose pressure levels whose saturation temperatures differ by at least 0.1 K.")
        if not 0 < pe < pc <= limits.maximum_pressure_pa:
            raise InputError("Keep condenser pressure above evaporator pressure and within the refrigerant model's range.")
        # Resolve temperature offsets and check that the inlet stays vapor and the valve can flash liquid.
        sh, sc = temperature_offsets(config, te, tc)
        config = replace(config, superheat_k=sh, subcooling_k=sc)
        max_sh = limits.maximum_model_k - SATURATION_MARGIN_K - (te + 273.15)
        if config.state1_temperature_c is not None and sh > max_sh:
            raise InputError(
                f"State 1 temperature must not exceed {limits.maximum_model_k - SATURATION_MARGIN_K - 273.15:.3g} °C "
                "for this refrigerant model."
            )
        _range(config.superheat_k, (0.0, max_sh), "Superheat at the current evaporator temperature", "K")
        max_sc = tc - te - MIN_FLASH_TEMPERATURE_GAP_K
        if config.subcooling_k > max_sc + 1e-10:
            if config.state3_temperature_c is not None:
                raise InputError(
                    f"State 3 temperature must be at least {te + MIN_FLASH_TEMPERATURE_GAP_K:.3g} °C "
                    f"and no greater than {tc:.3g} °C for this flash-valve cycle."
                )
            raise InputError(
                f"Subcooling at these pressure levels must be no greater than {max_sc:.3g} K. "
                "This keeps the condenser outlet at least 0.05 K above the evaporating temperature; "
                "the valve outlet must also remain a liquid–vapor mixture."
            )
        fluid = config.fluid
        # State 1 uses evaporator pressure and either saturated vapor quality or inlet temperature.
        if config.superheat_k <= 1e-10:
            s1 = _state(1, "Compressor inlet", "P", pe, "Q", 1, fluid, backend)
        else:
            s1 = _state(1, "Compressor inlet", "P", pe, "T",
                        te + 273.15 + config.superheat_k, fluid, backend)
        # Find the ideal outlet at condenser pressure with the same entropy as state 1.
        s2s = _state("2s", "Isentropic reference", "P", pc, "Smass", s1.s, fluid, backend)
        # Divide the ideal enthalpy rise by efficiency to get the actual rise, then solve state 2.
        h2 = s1.h + (s2s.h - s1.h) / config.efficiency
        s2 = _state(2, "Compressor outlet", "P", pc, "Hmass", h2, fluid, backend)
        # State 3 uses condenser pressure and either saturated liquid quality or outlet temperature.
        if config.subcooling_k <= 1e-10:
            s3 = _state(3, "Condenser outlet", "P", pc, "Q", 0, fluid, backend)
        else:
            s3 = _state(3, "Condenser outlet", "P", pc, "T",
                        tc + 273.15 - config.subcooling_k, fluid, backend)
        # Throttling preserves enthalpy, so use h3 with evaporator pressure to find state 4 and its quality.
        s4 = _state(4, "Valve outlet", "P", pe, "Hmass", s3.h, fluid, backend)
        if s4.quality is None or not 0 <= s4.quality < 1:
            raise InputError("The valve must discharge a liquid–vapor mixture. Reduce subcooling or revise the pressure levels.")
        # Calculate cooling, compressor work input, and heat rejection per kilogram from enthalpy differences.
        ql, win, qh = s1.h - s4.h, s2.h - s1.h, s2.h - s3.h
        if not all(isfinite(v) and v > 0 for v in (ql, win, qh)):
            raise InputError("These settings do not produce a refrigeration cycle with positive cooling and work input.")
        # Use the entered mass flow or divide the requested rate in watts by its energy per kilogram.
        if config.rate_mode == "mass_flow":
            mass_flow = config.rate_value
        else:
            specific_rate = {"cooling": ql, "power": win, "heat_rejection": qh}[config.rate_mode]
            mass_flow = config.rate_value * 1000 / specific_rate
        _positive(mass_flow, "Calculated refrigerant mass flow", "kg s⁻¹")
        states = (s1, s2, s3, s4)
        # Apply the control-volume sign convention to each device for the energy table.
        transfers = (
            Transfer("Compressor", "1 → 2", win, 0, -win, mass_flow),
            Transfer("Condenser", "2 → 3", -qh, -qh, 0, mass_flow),
            Transfer("Expansion valve", "3 → 4", s4.h - s3.h, 0, 0, mass_flow),
            Transfer("Evaporator", "4 → 1", ql, ql, 0, mass_flow),
        )
        # Check the first-law residual for every device, then scale the specific energy transfers to watts.
        residuals = tuple(mass_flow * (d.q_in - d.w_out - d.delta_h) for d in transfers)
        cooling_w, power_w, rejection_w = (mass_flow * n for n in (ql, win, qh))
        if not all(isfinite(v) and v > 0 for v in (cooling_w, power_w, rejection_w, ql / win)):
            raise InputError("This rate is too large or too small for finite numerical results. Choose a less extreme positive value.")
        # Check whole-cycle energy closure and return COP as specific cooling divided by specific work input.
        residual = fsum((rejection_w, -cooling_w, -power_w))
        return CycleResult(
            config, states, s2s, transfers, mass_flow, cooling_w, power_w, rejection_w,
            ql / win, residual, abs(residual) / rejection_w * 100,
            residuals, pc / pe, te, tc,
        )
    except InputError:
        raise
    except (ValueError, OverflowError, RuntimeError) as exc:
        raise InputError(
            "This operating point is outside the refrigerant property model's usable range. "
            "Reduce the pressure ratio or superheat, or revise the temperature levels."
        ) from exc

def sample_paths(result, backend=None, points=36):
    """Equilibrium loci plus a separately identified schematic compressor chord.

    The irreversible compressor's internal path is not determined by efficiency.
    The isenthalpic valve locus is an equilibrium-state construction, not a
    resolved spatial path through the valve.
    """
    backend = backend or default_backend()
    s1, s2, s3, s4 = result.states
    fluid = result.config.fluid
    # Evaluate one equilibrium state for each pair of properties sampled along a plotted process.
    def make(key1, values1, key2, values2):
        return tuple(_state("", "", key1, float(a), key2, float(b), fluid, backend)
                     for a, b in zip(values1, values2))
    # Hold entropy fixed for ideal compression, pressure fixed for heat exchangers, and enthalpy fixed for throttling.
    return {
        "ideal": make("P", np.geomspace(s1.p, s2.p, points), "Smass", [s1.s] * points),
        "compressor": (s1, s2),
        "condenser": make("P", [s2.p] * points, "Hmass", np.linspace(s2.h, s3.h, points)),
        "valve": make("P", np.geomspace(s3.p, s4.p, points), "Hmass", [s3.h] * points),
        "evaporator": make("P", [s4.p] * points, "Hmass", np.linspace(s4.h, s1.h, points)),
    }

def saturation_dome(fluid, backend=None, points=90):
    backend = backend or default_backend()
    limits = fluid_limits(fluid, backend)
    tmin, tmax = limits.minimum_saturation_k, limits.maximum_saturation_k
    temps = np.linspace(tmin, tmax, points)
    # Sample saturated liquid and saturated vapor at each temperature to trace both sides of the dome.
    branches = {
        name: tuple(_state("", "", "T", float(t), "Q", x, fluid, backend) for t in temps)
        for name, x in (("liquid", 0), ("vapor", 1))
    }
    # The operating limit stops short of the critical point. Plot that point
    # separately for pure fluids, using density and temperature rather than Q.
    if fluid != "R410A" and limits.critical_k <= limits.maximum_model_k:
        try:
            t = limits.critical_k
            p = backend.constant("pcrit", fluid)
            rho = backend.constant("rhocrit", fluid)
            h = backend.props("Hmass", "T", t, "Dmass", rho, fluid)
            s = backend.props("Smass", "T", t, "Dmass", rho, fluid)
            if all(isfinite(value) for value in (p, rho, h, s)) and p > 0 and rho > 0:
                critical = State("", "Critical point", p, t, h, s, 1 / rho, None, "Critical point")
                branches = {name: states + (critical,) for name, states in branches.items()}
        except (ValueError, RuntimeError):
            # Preserve the saturation branches if a backend rejects the endpoint.
            pass
    return branches

def sweep(config, variable, backend=None, points=15):
    from dataclasses import replace
    backend = backend or default_backend()
    # Hold saturation temperatures fixed unless that temperature is the variable.
    current = solve_cycle(config, backend)
    limits = fluid_limits(config.fluid, backend)
    low_c, high_c = limits.saturation_c
    temp_config = replace(config, specification="temperature",
                          low_value=current.evaporator_c, high_value=current.condenser_c)
    flow_low = current.mass_flow / 10
    flow_high = current.mass_flow * 10
    if flow_low <= 0:
        flow_low = current.mass_flow
    if not isfinite(flow_high):
        flow_high = current.mass_flow
    ranges = {
        "evaporator": np.linspace(low_c, min(high_c, current.condenser_c - MIN_TEMPERATURE_LIFT_K), points),
        "condenser": np.linspace(max(low_c, current.evaporator_c + MIN_TEMPERATURE_LIFT_K), high_c, points),
        "efficiency": np.unique(np.append(np.linspace(0.01, 1.0, points), current.config.efficiency)),
        # Follow the current scale, including industrial or very small systems.
        "mass_flow": np.geomspace(flow_low, flow_high, points),
    }
    rows = []
    # Solve a fresh cycle at each sample with one changed input. Keep invalid samples flagged in the results.
    for value in ranges[variable]:
        changes = ({"low_value": float(value)} if variable == "evaporator" else
                   {"high_value": float(value)} if variable == "condenser" else
                   {"efficiency": float(value)} if variable == "efficiency" else
                   {"rate_mode": "mass_flow", "rate_value": float(value)})
        try:
            r = solve_cycle(replace(temp_config, **changes), backend)
            rows.append({"Input": float(value), "COP": r.cop,
                         "Cooling (kW)": r.cooling_w / 1000,
                         "Power (kW)": r.power_w / 1000, "Valid": True})
        except InputError:
            rows.append({"Input": float(value), "COP": None, "Cooling (kW)": None,
                         "Power (kW)": None, "Valid": False})
    return rows
