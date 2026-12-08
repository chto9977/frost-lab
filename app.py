"""Run with: python -m streamlit run app.py"""
from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from cycle_model import (
    CycleInput, FLUIDS, RATE_LABELS, InputError, default_saturation_temperatures, fluid_limits,
    pressure_limits, sample_paths, saturation_dome, saturation_pressures, saturation_temperatures,
    solve_cycle,
)
from graphs import cycle_figure

# Show readable refrigerant names while passing model identifiers to the solver.
FLUID_LABELS = {
    "R134a": "1,1,1,2-Tetrafluoroethane (R134a)",
    "n-Propane": "Propane (R290)",
    "IsoButane": "Isobutane (R600a)",
    "Ammonia": "Ammonia (R717)",
    "Water": "Water / steam (R718)",
    "R22": "Chlorodifluoromethane (R22)",
    "R152A": "1,1-Difluoroethane (R152a)",
    "R1234yf": "2,3,3,3-Tetrafluoropropene (R1234yf)",
    "CarbonDioxide": "Carbon dioxide (R744)",
    "R410A": "R32/R125 blend (R410A)",
    "Nitrogen": "Nitrogen (R728)",
    "Methane": "Methane (R50)",
}

# Configure the page, load its stylesheet, and register the interactive cycle component.
ROOT = Path(__file__).parent
st.set_page_config(page_title="Frost Lab · Refrigeration Cycle Laboratory",
                   page_icon="❄", layout="wide", initial_sidebar_state="collapsed")
cycle_component = components.declare_component("frost_cycle", path=str(ROOT / "components" / "cycle"))
st.markdown((ROOT / "styles.css").read_text(), unsafe_allow_html=True)

# Cache the cycle calculation for unchanged operating inputs.
@st.cache_data(show_spinner=False)
def calculate(config):
    return solve_cycle(config)

# Cache the sampled process paths and saturation dome used by all three diagrams.
@st.cache_data(show_spinner=False)
def diagram_data(result):
    return sample_paths(result), saturation_dome(result.config.fluid)

# Store the starting selections and assembly state for each Streamlit session.
DEFAULTS = {
    "assembled": False, "assembly_slots": ["", "", "", ""], "running": True,
    "focus_state": "1", "seen_event": "",
    "mission_choice": "Deliver the café’s cooling",
    "fluid_choice": "R134a", "specification": "Saturation temperatures",
    "te": -10.0, "tc": 40.0, "pe": None, "pc": None,
    "compressor_model": "Ideal", "eta": .80,
    "inlet_model": "Saturated vapor", "superheat": 5.0,
    "outlet_model": "Saturated liquid", "subcooling": 5.0,
    "inlet_input": "Actual temperature T₁", "outlet_input": "Actual temperature T₃",
    "t1": None, "t3": None,
    "rate_mode_label": RATE_LABELS["mass_flow"], "mass_flow": .030,
    "cooling": 5.0, "power": 1.75, "heat_rejection": 6.0,
}
# Restore missing defaults on reruns while keeping the user's current selections.
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value.copy() if isinstance(value, list) else value
    else:
        # Retain values of controls hidden by another specification mode.
        st.session_state[key] = st.session_state[key]

# Translate old saved widget labels into labels used by this version of the app.
legacy_rate_modes = {
    "Specify mass flow": "mass_flow",
    "Meet a cooling demand": "cooling",
    "Cooling demand": "cooling",
    "Set a compressor power budget": "power",
    "Compressor work": "power",
    "Compressor shaft work input": "power",
    "Heat rejection": "heat_rejection",
}
saved_rate_label = st.session_state.rate_mode_label.split(" · ", 1)[0]
previous_rate_mode = legacy_rate_modes.get(saved_rate_label)
if previous_rate_mode:
    st.session_state.rate_mode_label = RATE_LABELS[previous_rate_mode]
else:
    st.session_state.rate_mode_label = saved_rate_label
if st.session_state.outlet_model == "Subcooled liquid":
    st.session_state.outlet_model = "Compressed liquid"
if st.session_state.mission_choice == "Improve the operating point":
    st.session_state.mission_choice = "Improve the cycle performance"

def change_refrigerant():
    fluid = FLUIDS[st.session_state.fluid_choice]
    previous = st.session_state.get("previous_fluid", "R134a")
    st.session_state.previous_fluid = fluid
    if default_saturation_temperatures(fluid) != default_saturation_temperatures(previous):
        st.session_state.te, st.session_state.tc = default_saturation_temperatures(fluid)
        # Clear temperatures and pressures derived for the previous refrigerant.
        for key in ("t1", "t3", "pe", "pc"):
            st.session_state[key] = None

def reset_settings():
    # Restore the operating inputs from the defaults when the user clicks Reset.
    for key in (
        "fluid_choice", "specification", "te", "tc", "compressor_model", "eta",
        "inlet_model", "superheat", "outlet_model", "subcooling",
        "inlet_input", "outlet_input", "t1", "t3",
        "rate_mode_label", "mass_flow", "cooling", "power", "heat_rejection",
    ):
        st.session_state[key] = DEFAULTS[key]
    st.session_state.pe = None
    st.session_state.pc = None
    st.session_state.previous_fluid = "R134a"

def rebuild():
    st.session_state.assembled = False
    st.session_state.assembly_slots = ["", "", "", ""]
    # Keep the last event acknowledged so an old assembled event cannot reopen
    # the loop while the component receives its new empty slots.

# Pause or resume the visual flow animation independently of the steady-state solution.
def toggle_flow():
    st.session_state.running = not st.session_state.running

# Carry the last solved pressure levels across when switching between pressure and temperature inputs.
def switch_basis():
    previous = st.session_state.get("last_result")
    if previous is None or previous.config.fluid != FLUIDS[st.session_state.fluid_choice]:
        return
    if st.session_state.specification == "Pressures":
        st.session_state.pe = previous.states[0].p / 1000
        st.session_state.pc = previous.states[2].p / 1000
        st.session_state.pressure_fluid = previous.config.fluid
    else:
        st.session_state.te = previous.evaporator_c
        st.session_state.tc = previous.condenser_c

# Carry the solved state across when switching between actual temperature and a temperature offset.
def switch_state_temperature_basis(state_number):
    previous = st.session_state.get("last_result")
    if (previous is None or not st.session_state.get("operating_point_valid", False)
            or previous.config.fluid != FLUIDS[st.session_state.fluid_choice]):
        return
    if state_number == 1:
        if st.session_state.inlet_input == "Actual temperature T₁":
            st.session_state.t1 = previous.states[0].t - 273.15
        else:
            st.session_state.superheat = previous.config.superheat_k
    else:
        if st.session_state.outlet_input == "Actual temperature T₃":
            st.session_state.t3 = previous.states[2].t - 273.15
        else:
            st.session_state.subcooling = previous.config.subcooling_k

# Process each component event once, then unlock the cycle or synchronize the selected state.
def handle_event(event):
    if not event or event.get("nonce") == st.session_state.seen_event:
        return
    st.session_state.seen_event = event.get("nonce")
    if event.get("event") == "assembled":
        expected = ["Compressor", "Condenser", "Expansion valve", "Evaporator"]
        if event.get("slots") == expected:
            st.session_state.assembled = True
            st.session_state.assembly_slots = expected
            st.session_state.running = True
            st.rerun()
    if event.get("event") == "focus" and event.get("state") in ("1", "2", "3", "4"):
        if event["state"] != st.session_state.focus_state:
            st.session_state.focus_state = event["state"]
            st.rerun()

# Build the numbered section heading and its optional jump-link target.
def step(number, title, description="", anchor=None):
    target = f' id="{anchor}"' if anchor else ""
    detail = f"<p>{description}</p>" if description else ""
    st.markdown(
        f'<div class="section-heading"{target}><span class="step-number">{number}</span>'
        f'<h2>{title}</h2>{detail}</div>',
        unsafe_allow_html=True,
    )

# Build a result card that expands to show its formula and explanation.
def metric(label, value, unit, accent, symbol, formula, detail):
    detail_html = f"<p>{detail}</p>" if detail else ""
    return (
        f'<details class="metric-card {accent}"><summary>'
        f'<span class="metric-label">{label}</span>'
        f'<span class="metric-value rate-equation">{symbol} = {value}<span>{unit}</span></span>'
        '<span class="metric-note">Formula</span></summary>'
        f'<div class="metric-formula"><strong>{formula}</strong>{detail_html}</div></details>'
    )

# Render a stacked fraction inside the HTML result cards.
def fraction(numerator, denominator):
    return (f'<span class="math-fraction"><span>{numerator}</span>'
            f'<span>{denominator}</span></span>')

# Keep the displayed precision consistent and preserve very small or large readings.
def fmt(value, decimals=2, signed=False):
    sign = "+" if signed else ""
    if value and (abs(value) >= 1e5 or abs(value) < 10 ** (-decimals)):
        return format(value, sign + ".4g")
    return format(value, sign + "." + str(decimals) + "f")

def table_html(headers, rows, active=None, total=False, footer=""):
    html = '<div class="table-scroll"><table class="lab-table"><thead><tr>'
    html += "".join("<th>" + h + "</th>" for h in headers) + "</tr></thead><tbody>"
    # Render each table row and apply the selected-state or totals style where appropriate.
    for i, row in enumerate(rows):
        cls = "total" if total and i == len(rows) - 1 else ("active" if str(row[0]) == active else "")
        html += '<tr class="' + cls + '">' + "".join("<td>" + str(v) + "</td>" for v in row) + "</tr>"
    return html + "</tbody>" + footer + "</table></div>"

# Define result fields, display units, and conversion factors used by the challenge panel.
MISSION_METRICS = {
    "Cooling capacity": ("cooling_w", 0.001, "kW", 5.0, r"\dot Q_L"),
    "Compressor input": ("power_w", 0.001, "kW", 2.0, r"\dot W_{\mathrm{in}}"),
    "Heat rejected": ("rejection_w", 0.001, "kW", 6.0, r"\dot Q_H"),
    "COP": ("cop", 1.0, "", 3.0, r"\mathrm{COP}_R"),
    "Mass flow rate": ("mass_flow", 1.0, "kg s⁻¹", 0.04, r"\dot m"),
    "Compressor efficiency": (None, 100.0, "%", 80.0, r"\eta_c"),
}
# Define the preset goals as a metric, comparison rule, target, and tolerance.
MISSION_GOALS = {
    "Deliver the café’s cooling": [
        ("Cooling capacity", "Match", 5.0, 2.0),
        ("Compressor input", "At most", 2.0, 0.0),
        ("Compressor efficiency", "Match", 80.0, 0.0),
    ],
    "Improve the cycle performance": [
        ("Cooling capacity", "Match", 5.0, 2.0),
        ("COP", "At least", 3.0, 0.0),
        ("Compressor efficiency", "Match", 70.0, 0.0),
    ],
    "Run on limited power": [
        ("Cooling capacity", "At least", 3.0, 0.0),
        ("Compressor input", "At most", 1.0, 0.0),
    ],
    "Recover condenser heat": [
        ("Heat rejected", "At least", 6.0, 0.0),
        ("COP", "At least", 3.0, 0.0),
    ],
    "Cool with limited refrigerant flow": [
        ("Cooling capacity", "At least", 5.0, 0.0),
        ("Mass flow rate", "At most", 0.04, 0.0),
    ],
}

# Collect a custom goal and any tolerance needed for a match.
def custom_mission_goal(label, options, key):
    metric_name = st.selectbox(label, options, key=f"{key}_metric")
    _, _, unit, default, variable = MISSION_METRICS[metric_name]
    st.caption(f"{metric_name} uses the symbol ${variable}$.")
    rule = st.selectbox("Goal type", ("Match", "At least", "At most"), key=f"{key}_rule")
    target_label = f"Target [{unit}]" if unit else "Target"
    limits = {"max_value": 100.0} if metric_name == "Compressor efficiency" else {}
    target = st.number_input(
        target_label, min_value=0.000001, value=default, format="%.6g",
        key=f"{key}_{metric_name}_target", **limits,
    )
    tolerance = 0.0
    if rule == "Match":
        tolerance = st.number_input(
            "Allowed difference [%]", min_value=0.0, max_value=100.0,
            value=2.0, step=0.5, key=f"{key}_{metric_name}_tolerance",
        )
    return metric_name, rule, target, tolerance

# Calculate whether the result meets a target and how far it is from that target.
def evaluate_goal(actual, rule, target, tolerance):
    difference = (actual - target) / target * 100
    bounds = {"Match": (-tolerance, tolerance),
              "At least": (0, float("inf")), "At most": (float("-inf"), 0)}
    low, high = bounds[rule]
    passed = low - 1e-8 <= difference <= high + 1e-8
    return difference, passed

# Use the missed goal and the current input mode to suggest a relevant operating adjustment.
def mission_hint(name, difference, rate_mode, fixed_efficiency):
    direction = "increase" if difference < 0 else "decrease"
    efficiency_hint = "" if fixed_efficiency else " Higher compressor efficiency can also help."
    if name == "Compressor efficiency":
        return "Choose Nonideal compression and enter the target efficiency as a fraction. Ideal sets it to 1."
    if name == "COP":
        if difference < 0:
            return "Try raising the evaporator setting or lowering the condenser setting to reduce the pressure lift." + efficiency_hint
        return "If the goal calls for a lower COP, try increasing the pressure lift. Changing only flow leaves COP unchanged."
    controlled_rate = {
        "Mass flow rate": "mass_flow", "Cooling capacity": "cooling", "Compressor input": "power",
        "Heat rejected": "heat_rejection",
    }.get(name)
    if controlled_rate == rate_mode:
        return f"{direction.capitalize()} the selected operating input under Flow, then check any other requirement."
    if name == "Mass flow rate":
        if rate_mode == "cooling" and difference > 0:
            return "At fixed cooling demand, try adding subcooling to deliver more cooling per kilogram and reduce the required mass flow."
        return f"To set flow directly, select Mass flow rate under Flow and {direction} the input. Recheck cooling and power."
    if name == "Compressor input" and rate_mode == "cooling":
        if difference > 0:
            return "At fixed cooling demand, raise COP to reduce shaft power. Try reducing the pressure lift." + efficiency_hint
        return "At fixed cooling, increasing the pressure lift tends to increase shaft power. Try a small change and recheck COP."
    if name == "Cooling capacity" and rate_mode == "power":
        if difference < 0:
            return "At fixed compressor work rate, raise COP to get more cooling. Try reducing the pressure lift." + efficiency_hint
        return "At fixed compressor work rate, increasing the pressure lift tends to reduce cooling. Recheck any COP requirement."
    if rate_mode == "heat_rejection" and name in ("Cooling capacity", "Compressor input"):
        higher_cop = (difference < 0) == (name == "Cooling capacity")
        effect = ("a higher COP gives more cooling and requires less shaft power" if higher_cop else
                  "a lower COP gives less cooling and requires more shaft power")
        adjustment = "Reduce" if higher_cop else "Increase"
        return f"With heat rejection fixed, {effect}. {adjustment} the pressure lift and recheck the goal."
    if name == "Compressor input" and rate_mode == "mass_flow" and difference > 0:
        return "At fixed mass flow, try reducing the pressure lift to lower compressor work per kilogram." + efficiency_hint
    if name == "Cooling capacity" and rate_mode == "mass_flow" and difference < 0:
        return "Try adding subcooling to increase cooling per kilogram, or raise the mass flow if the mission allows it."
    if name == "Heat rejected" and rate_mode == "cooling":
        return f"Heat rejected equals cooling plus compressor input. With cooling fixed, {direction} shaft power and recheck COP."
    labels = {"mass_flow": "mass flow", "cooling": "cooling demand", "power": "compressor work rate",
              "heat_rejection": "heat rejection rate"}
    return f"At fixed state conditions, {direction} the specified {labels[rate_mode]} and recheck the other requirements."

def show_engineering_challenge(result):
    with st.expander("Try an engineering challenge"):
        mission = st.selectbox("Choose a mission", [*MISSION_GOALS, "Set your own goals"], key="mission_choice")
        if mission == "Set your own goals":
            primary = custom_mission_goal("First goal", list(MISSION_METRICS), "mission_primary")
            goals = [primary]
            if st.checkbox("Add a second goal", key="mission_two_goals"):
                options = [name for name in MISSION_METRICS if name != primary[0]]
                goals.append(custom_mission_goal("Second goal", options, "mission_secondary"))
        else:
            goals = MISSION_GOALS[mission]
        st.caption("Set your goals here and adjust the operating controls.")
        if result is None:
            st.info("Correct the operating inputs to check your progress.")
            return
        fixed_efficiency = any(name == "Compressor efficiency" for name, *_ in goals)
        passed_count = 0
        hints = []
        # Convert each solved result to the goal's units, then check it against the target.
        for name, rule, target, tolerance in goals:
            attr, factor, unit, _, variable = MISSION_METRICS[name]
            actual = (getattr(result, attr) if attr else result.config.efficiency) * factor
            difference, passed = evaluate_goal(actual, rule, target, tolerance)
            passed_count += passed
            symbol = {"Match": "=", "At least": "≥", "At most": "≤"}[rule]
            digits = 4 if name == "Mass flow rate" else 2
            unit_text = f" {unit}" if unit else ""
            tolerance_text = f" (±{tolerance:g}%)" if rule == "Match" and tolerance else ""
            if abs(difference) <= 1e-8:
                comparison = "On target"
            else:
                direction = "below" if difference < 0 else "above"
                comparison = f"**{fmt(difference, 2, True)} %** {direction} target"
            st.markdown(f"{'✅' if passed else '○'} **{name}** (${variable}$) "
                        f"**{symbol} {fmt(target, digits)}{unit_text}**{tolerance_text}  \n"
                        f"Actual **{fmt(actual, digits)}{unit_text}** · {comparison}")
            if not passed:
                hints.append((name, mission_hint(name, difference, result.config.rate_mode, fixed_efficiency)))
        st.progress(passed_count / len(goals), text=f"{passed_count} of {len(goals)} goals met")
        if hints:
            # Show a hint for each goal the current operating point misses.
            for name, hint in hints:
                variable = MISSION_METRICS[name][-1]
                st.info(f"**{name} hint** (${variable}$) · {hint}")
        else:
            st.success("Mission complete. All goals are met.")

# Render the page header and navigation for the assembly and operation stages.
st.markdown(
    '<div class="masthead"><div class="brand"><span class="brand-icon">❄</span>'
    'FROST<span class="brand-light">LAB</span></div>'
    '<span class="sssf-tag">STEADY STATE · STEADY FLOW</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero"><h1>Refrigeration Cycle Laboratory</h1>'
    '<p>Assemble the cycle, set its operating conditions, and discover its thermodynamic properties.</p></div>',
    unsafe_allow_html=True,
)
assembled = st.session_state.assembled
if assembled:
    journey = (
        '<a href="#operate" target="_self" class="done">✓ &nbsp; Assemble</a><i></i>'
        '<a href="#operate" target="_self" class="current">02 &nbsp; Operate &amp; understand</a>'
    )
else:
    journey = (
        '<a href="#assemble" target="_self" class="current">01 &nbsp; Assemble</a><i></i>'
        '<span class="locked" title="Assemble the loop first">02 &nbsp; Operate &amp; understand</span>'
    )
st.markdown(
    '<nav class="journey" aria-label="Lab steps">' + journey + '</nav>',
    unsafe_allow_html=True,
)

# Show the assembly exercise first and unlock operating controls after the loop is assembled.
if not assembled:
    step("01", "First, give every component a job.", anchor="assemble")
    event = cycle_component(builder=True, slots=st.session_state.assembly_slots,
                            focus="1", running=False, key="circuit")
    handle_event(event)
    st.markdown(
        '<div class="learning-strip"><b>Think like an engineer</b>'
        '<span>Raise vapor pressure → release heat → reduce pressure → absorb heat.</span></div>',
        unsafe_allow_html=True,
    )
    st.info("Once your loop is assembled correctly, the operating controls, tables, diagrams, and missions unlock here on this page.")
    st.caption("The moving-flow display will represent steady operation. This lab does not model cooldown, startup, or stored energy versus time.")
    st.stop()

step("02", "Operate & understand.",
     "Set the operating inputs, follow the results, and explore all three cycle diagrams and the challenges below.",
     anchor="operate")
# Put operating inputs on the left and the cycle diagram and challenges on the right.
controls, visual = st.columns([.42, .58], gap="medium")
result = None
error = None
st.session_state.operating_point_valid = False
with controls:
    with st.container(border=True):
        st.markdown('<div class="panel-kicker">OPERATING CONTROLS</div>', unsafe_allow_html=True)
        st.markdown('<div class="control-group-label">FLOW</div>', unsafe_allow_html=True)
        # Choose which rate the user sets directly and show its corresponding symbol and units.
        rate_symbols = {
            "mass_flow": r"\dot m",
            "cooling": r"\dot Q_L",
            "power": r"\dot W_{\mathrm{in}}",
            "heat_rejection": r"\dot Q_H",
        }
        flow_mode, flow_value = st.columns(2, gap="medium")
        with flow_mode:
            st.markdown("Set operating input")
            mode_label = st.selectbox("Set operating input", list(RATE_LABELS.values()),
                                      key="rate_mode_label", label_visibility="collapsed")
            rate_mode = next(mode for mode, label in RATE_LABELS.items() if label == mode_label)
        with flow_value:
            unit, step_size = ("kg s⁻¹", .01) if rate_mode == "mass_flow" else ("kW", 1.0)
            st.markdown(f"{mode_label}, ${rate_symbols[rate_mode]}$ [{unit}]")
            rate_value = st.number_input(f"{mode_label} [{unit}]", step=step_size, format="%.6g",
                                         key=rate_mode, label_visibility="collapsed")
        st.markdown('<div class="control-divider"></div>', unsafe_allow_html=True)
        pressure_controls, state_controls = st.columns(2, gap="medium")
        # Collect the refrigerant and either saturation temperatures or absolute pressures.
        with pressure_controls:
            st.markdown('<div class="control-group-label">PRESSURE &amp; TEMPERATURE</div>', unsafe_allow_html=True)
            choice = st.selectbox(
                "Working refrigerant", list(FLUIDS), key="fluid_choice",
                format_func=lambda option: FLUID_LABELS[FLUIDS[option]],
                on_change=change_refrigerant,
            )
            fluid = FLUIDS[choice]
            if fluid == "Water":
                st.caption("Water/steam starts at 10 °C evaporation and 40 °C condensation. The evaporator operates under vacuum at this setting.")
            elif fluid == "CarbonDioxide":
                st.caption("CO₂ uses a subcritical cycle here. Start at −10 °C evaporation and 20 °C condensation.")
            elif fluid in ("Nitrogen", "Methane"):
                te_start, tc_start = default_saturation_temperatures(fluid)
                st.caption(f"Cryogenic example: {te_start:g} °C evaporation and {tc_start:g} °C condensation.")
            elif fluid == "R410A":
                st.caption("The evaporator setting uses the saturated-vapor (dew) temperature. "
                           "The condenser setting uses the saturated-liquid (bubble) temperature.")
            limits = None
            try:
                limits = fluid_limits(fluid)
            except ImportError:
                error = "CoolProp is missing. Install requirements.txt, then restart the app."
            except (ValueError, RuntimeError) as exc:
                error = "The fluid property limits could not be read: " + str(exc)
            basis = st.radio("Set the pressure levels using", ["Saturation temperatures", "Pressures"],
                             key="specification", horizontal=True, on_change=switch_basis)
            if basis == "Saturation temperatures":
                low = st.number_input("Evaporator [°C]", step=1.0, format="%.1f", key="te",
                                      help="Saturated-vapor temperature at the evaporator pressure P₁ = P₄. For R410A, state 4 can have a different temperature.")
                high = st.number_input("Condenser [°C]", step=1.0, format="%.1f", key="tc",
                                       help="Condensing saturation temperature at P₃ = P₂. It equals actual T₃ only for saturated liquid; the compressed-liquid temperature is set separately below.")
                if limits:
                    lo_c, hi_c = limits.saturation_c
                    st.caption(
                        f"Saturation range: {lo_c:.2f} to {hi_c:.2f} °C. "
                        "The condenser must be at least 0.1 K warmer than the evaporator."
                    )
                st.caption("These are saturation temperatures at the evaporator and condenser pressures. "
                           "Set actual inlet and outlet temperatures under Superheat & Subcooling.")
                specification = "temperature"
            else:
                try:
                    # Values are preserved after editing; a fluid change gets appropriate defaults.
                    if st.session_state.pe is None or st.session_state.get("pressure_fluid") != fluid:
                        pe, pc = saturation_pressures(fluid)
                        st.session_state.pe, st.session_state.pc = pe, pc
                        st.session_state.pressure_fluid = fluid
                    bounds = pressure_limits(fluid)
                    low = st.number_input("Evaporator [kPa]", step=5.0, format="%.2f", key="pe",
                                          help="Low-side pressure shared by state 4 at the evaporator inlet and state 1 at the compressor inlet.")
                    high = st.number_input("Condenser [kPa]", step=10.0, format="%.2f", key="pc",
                                           help="High-side pressure shared by state 2 at the compressor outlet and state 3 at the condenser outlet.")
                    st.caption(
                        f"Evaporator range: {bounds['low'][0]:.5g} to {bounds['low'][1]:.5g} kPa. "
                        f"Condenser range: {bounds['high'][0]:.5g} to {bounds['high'][1]:.5g} kPa. "
                        "Condenser pressure must be higher."
                    )
                except ImportError:
                    low, high = 200.0, 1000.0
                    error = "CoolProp is missing. Install the packages listed in requirements.txt, then restart the app."
                specification = "pressure"

            # Used for guidance and initial widget values, not as a substitute for
            # resolving/validating the actual pressure levels in the solver.
            te_hint, tc_hint = None, None
            if specification == "temperature":
                te_hint, tc_hint = float(low), float(high)
            elif not error:
                try:
                    te_hint, tc_hint = saturation_temperatures(fluid, float(low), float(high))
                except (ValueError, RuntimeError):
                    pass
        # Set compressor efficiency, inlet superheat, and condenser outlet subcooling.
        with state_controls:
            st.markdown('<div class="control-group-label">COMPRESSION</div>', unsafe_allow_html=True)
            comp = st.radio("Compressor model", ["Ideal", "Nonideal"], key="compressor_model", horizontal=True)
            if comp == "Nonideal":
                eta = st.number_input("Isentropic efficiency", step=.01, format="%.5g", key="eta",
                                      help="Any value with 0 < ηc ≤ 1. The resulting outlet must remain inside the fluid property model.")
                st.caption(r"$0<\eta_c\leq1$. Outlet temperature must stay within the fluid model.")
            else:
                eta = 1.0
                st.caption(r"Ideal compression: $\eta_c = 1$; outlet entropy equals inlet entropy.")
            st.markdown('<div class="control-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="control-group-label">SUPERHEAT &amp; SUBCOOLING</div>', unsafe_allow_html=True)
            inlet = st.selectbox("Compressor inlet · state 1", ["Saturated vapor", "Superheated vapor"], key="inlet_model")
            sh, sc, actual_t1, actual_t3 = 0.0, 0.0, None, None
            if inlet == "Superheated vapor":
                inlet_input = st.radio(
                    "Specify state 1 using", ["Actual temperature T₁", "Superheat"],
                    key="inlet_input", on_change=switch_state_temperature_basis, args=(1,),
                )
                if inlet_input == "Actual temperature T₁":
                    if st.session_state.t1 is None:
                        st.session_state.t1 = (-10.0 if te_hint is None else te_hint) + st.session_state.superheat
                    actual_t1 = st.number_input(
                        "State 1 · actual T₁ [°C]", step=1.0, format="%.6g", key="t1",
                        help="Used with evaporator pressure to look up superheated-vapor properties. T₁ must be at least Te.",
                    )
                    if te_hint is not None:
                        st.caption(f"At this pressure, saturation is {te_hint:.3g} °C; derived superheat is {actual_t1-te_hint:.3g} K.")
                else:
                    sh = st.number_input("Superheat [K]", step=1.0, key="superheat", format="%.6g",
                                         help="Nonnegative. Te + superheat must remain within the refrigerant model.")
                    if te_hint is not None:
                        st.caption(f"Actual inlet temperature T₁ = {te_hint+sh:.3g} °C.")
            else:
                st.caption(r"Saturated inlet: $T_1=T_e$. Select superheated vapor to enter a different inlet temperature.")
            outlet = st.selectbox("Condenser outlet · state 3", ["Saturated liquid", "Compressed liquid"], key="outlet_model")
            if outlet == "Compressed liquid":
                outlet_input = st.radio(
                    "Specify state 3 using", ["Actual temperature T₃", "Subcooling"],
                    key="outlet_input", on_change=switch_state_temperature_basis, args=(3,),
                )
                if outlet_input == "Actual temperature T₃":
                    if st.session_state.t3 is None:
                        st.session_state.t3 = (40.0 if tc_hint is None else tc_hint) - st.session_state.subcooling
                    actual_t3 = st.number_input(
                        "State 3 · actual T₃ [°C]", step=1.0, format="%.6g", key="t3",
                        help="Used with condenser pressure to look up compressed-liquid properties. T₃ must not exceed Tc.",
                    )
                    if tc_hint is not None:
                        st.caption(f"At this pressure, saturation is {tc_hint:.3g} °C; derived subcooling is {tc_hint-actual_t3:.3g} K.")
                else:
                    sc = st.number_input("Subcooling [K]", step=1.0, key="subcooling", format="%.6g",
                                         help="Nonnegative; the valve outlet must remain a liquid–vapor mixture.")
                    if tc_hint is not None:
                        st.caption(f"Actual liquid-outlet temperature T₃ = {tc_hint-sc:.3g} °C.")
            else:
                st.caption(r"Saturated outlet: $T_3=T_c$. Select compressed liquid to enter a different liquid temperature.")
            st.button("↺  Reset operating settings", on_click=reset_settings, use_container_width=True)
        # Send the current controls to the solver and retain a valid result for input-mode switches.
        config = CycleInput(fluid, specification, float(low), float(high), float(eta),
                            float(sh), float(sc), rate_mode, float(rate_value),
                            state1_temperature_c=actual_t1, state3_temperature_c=actual_t3)
        if not error:
            try:
                result = calculate(config)
                st.session_state.last_result = result
                st.session_state.operating_point_valid = True
            except ImportError:
                error = "CoolProp is missing. Install the packages listed in requirements.txt, then restart the app."
            except InputError as exc:
                error = str(exc)
        if error:
            st.error(error)

with visual:
    actions = st.columns([1.1, 1.1, 1.5])
    with actions[0]:
        st.button("Ⅱ  Pause flow" if st.session_state.running else "▶  Animate flow",
                  on_click=toggle_flow, use_container_width=True, type="primary", disabled=result is None)
    with actions[1]:
        st.button("↻  Rebuild loop", on_click=rebuild, use_container_width=True)
    with actions[2]:
        st.markdown('<div class="live-note">● &nbsp; Inputs update the cycle immediately</div>', unsafe_allow_html=True)
    # Send the solved states and animation settings to the browser component.
    event = cycle_component(
        builder=False, slots=st.session_state.assembly_slots,
        result=result.as_dict() if result else None,
        running=st.session_state.running and result is not None,
        focus=st.session_state.focus_state, invalid=result is None, key="circuit",
    )
    handle_event(event)
    show_engineering_challenge(result)
    if not result:
        st.warning("Revise the operating inputs to calculate the cycle. Results from a previous setting are not displayed.")

# Stop before rendering calculated tables or plots when the inputs are invalid.
if result is None:
    st.markdown('<h3 class="subheading">Cycle results</h3>',
                unsafe_allow_html=True)
    st.info("The operating inputs above need correction before the result tables, cycle diagrams, and missions can be calculated. "
            "The message in the controls explains which values need changing. State explanations remain available.")
    st.markdown('<div class="jump-links"><a href="#operate" target="_self">↑ Return to operating inputs</a></div>',
                unsafe_allow_html=True)
    st.stop()
r = result
# Choose the displayed mass-flow formula for the rate input selected by the user.
mass_formula, mass_detail = {
    "mass_flow": ("ṁ = entered mass flow rate", "Your input sets the flow through all four devices."),
    "cooling": ("ṁ = " + fraction("Q̇<sub>L</sub>", "<i>h</i><sub>1</sub> − <i>h</i><sub>4</sub>"), "The app divides cooling demand by the cooling provided per kilogram."),
    "power": ("ṁ = " + fraction("Ẇ<sub>in</sub>", "<i>h</i><sub>2</sub> − <i>h</i><sub>1</sub>"), "The app divides the specified shaft power by the compressor work per kilogram."),
    "heat_rejection": ("ṁ = " + fraction("Q̇<sub>H</sub>", "<i>h</i><sub>2</sub> − <i>h</i><sub>3</sub>"),
                       ""),
}[r.config.rate_mode]
# Show the solved rates and COP, with watts converted to kilowatts.
st.markdown(
    '<div class="metrics">' +
    metric("COOLING CAPACITY", fmt(r.cooling_w / 1000), "kW", "blue", "Q̇<sub>L</sub>",
           "Q̇<sub>L</sub> = ṁ(h₁ − h₄)", "The evaporator absorbs heat as refrigerant moves from state 4 to state 1.") +
    metric("COMPRESSOR INPUT", fmt(r.power_w / 1000), "kW", "purple", "Ẇ<sub>in</sub>",
           "Ẇ<sub>in</sub> = ṁ(h₂ − h₁)", "Shaft power raises the refrigerant enthalpy from state 1 to state 2.") +
    metric("HEAT REJECTED", fmt(r.rejection_w / 1000), "kW", "red", "Q̇<sub>H</sub>",
           "Q̇<sub>H</sub> = ṁ(h₂ − h₃)", "The condenser releases heat as refrigerant moves from state 2 to state 3.") +
    metric("CYCLE COP", fmt(r.cop), "", "green", "COP<sub>R</sub>",
           "COP<sub>R</sub> = " + fraction("Q̇<sub>L</sub>", "Ẇ<sub>in</sub>"), "Cooling provided per unit of shaft power.") +
    metric("MASS FLOW RATE", fmt(r.mass_flow, 4), "kg s⁻¹", "teal", "ṁ", mass_formula, mass_detail) +
    '</div>', unsafe_allow_html=True,
)

# Show the whole-cycle energy balance and compressor pressure ratio next to the results.
st.markdown(
    '<div class="balance-banner"><strong class="balance-title">FOLLOW THE ENERGY</strong>'
    '<div class="balance-equation"><b>Q̇<sub>L</sub> + Ẇ<sub>in</sub> = Q̇<sub>H</sub></b>'
    f'<div>{fmt(r.cooling_w / 1000)} kW absorbed + {fmt(r.power_w / 1000)} kW work in'
    f' ≈ {fmt(r.rejection_w / 1000)} kW rejected</div></div>'
    f'<small>Pressure ratio {fraction("<i>P</i><sub>2</sub>", "<i>P</i><sub>1</sub>")}'
    f' = {fmt(r.pressure_ratio)}</small></div>',
    unsafe_allow_html=True,
)

st.markdown('<h3 class="subheading">State properties</h3>', unsafe_allow_html=True)
headers = [
    "State", "Location", "Pressure, <i>P</i><br><small>[kPa]</small>", "Temperature, <i>T</i><br><small>[°C]</small>",
    "Quality, <i>x</i><br><small>[-]</small>",
    "Specific enthalpy, <i>h</i><br><small>[kJ kg<sup>−1</sup>]</small>",
    "Specific entropy, <i>s</i><br><small>[kJ kg<sup>−1</sup> K<sup>−1</sup>]</small>",
    "Specific volume, <i>v</i><br><small>[m<sup>3</sup> kg<sup>−1</sup>]</small>", "Phase",
]
# Convert SI properties to report units and build one row for each refrigerant state.
rows = [[s.number, escape(s.location), f"{s.p/1000:.2f}", f"{s.t-273.15:.2f}",
         '<span title="Quality is undefined for single-phase superheated vapor or compressed liquid">N/A</span>'
         if s.quality is None else f"{s.quality:.4f}",
         f"{s.h/1000:.3f}", f"{s.s/1000:.4f}", f"{s.v:.5g}",
         '<span class="phase-badge">' + escape(s.phase) + '</span>'] for s in r.states]
st.markdown(table_html(headers, rows, st.session_state.focus_state), unsafe_allow_html=True)
st.caption("N/A means quality is undefined for that single-phase state.")
st.caption(f"Ideal comparison outlet 2s: h₂ₛ = {r.ideal_outlet.h/1000:.3f} kJ kg⁻¹; "
           f"s₂ₛ = s₁ = {r.ideal_outlet.s/1000:.4f} kJ kg⁻¹ K⁻¹. This is not a fifth physical stream.")

# List the signed enthalpy, heat, and work changes across each device.
st.markdown('<h3 class="subheading">What changes between the states?</h3>', unsafe_allow_html=True)
st.markdown("**Sign convention:** heat is positive **into** the refrigerant. Shaft work is positive **out**, so compressor work appears as a negative value.")
headers2 = [
    "Component", "States", "Δ<i>h</i><br><small>[kJ kg<sup>−1</sup>]</small>",
    "<i>q</i><sub>in</sub><br><small>[kJ kg<sup>−1</sup>]</small>",
    "<i>w</i><sub>out</sub><br><small>[kJ kg<sup>−1</sup>]</small>",
    "Q̇<sub>in</sub><br><small>[kW]</small>", "Ẇ<sub>out</sub><br><small>[kW]</small>",
]
# Build one row per device, converting specific energies to kJ/kg and rates to kW.
rows2 = [[d.name, d.change, fmt(d.delta_h/1000,3,True), fmt(d.q_in/1000,3,True),
          fmt(d.w_out/1000,3,True), fmt(d.mass_flow*d.q_in/1000,3,True),
          fmt(d.mass_flow*d.w_out/1000,3,True)] for d in r.transfers]
# Sum each signed energy column to show the net change around the loop.
sums = [sum(getattr(d, key) for d in r.transfers) / 1000 for key in ("delta_h", "q_in", "w_out")]
rows2.append(["Cycle total", "", fmt(sums[0],3,True), fmt(sums[1],3,True),
              fmt(sums[2],3,True), fmt(sums[1]*r.mass_flow,3,True), fmt(sums[2]*r.mass_flow,3,True)])
expectation = (
    '<tfoot><tr class="expectation">'
    '<th scope="row" colspan="2">Expectation</th>'
    '<td>∑ Δ<i>h</i> = 0</td>'
    '<td colspan="2">∑ <i>q</i><sub>in</sub> = ∑ <i>w</i><sub>out</sub></td>'
    '<td colspan="2">∑ Q̇<sub>in</sub> = ∑ Ẇ<sub>out</sub></td>'
    '</tr></tfoot>'
)
st.markdown(table_html(headers2, rows2, total=True, footer=expectation), unsafe_allow_html=True)

st.markdown('<h3 class="subheading">Cycle Diagrams</h3>', unsafe_allow_html=True)
diagram_view = st.radio("Diagram view", ("Full saturation curve", "Zoom to cycle"),
                        horizontal=True, key="diagram_view")
with st.spinner("Tracing refrigerant properties…"):
    paths, dome = diagram_data(r)
# Render one chart per property pair using the same solved cycle and sampled curves.
for kind, title in zip(
    ("ph", "ts", "pv"),
    ("Pressure–enthalpy (P–h)", "Temperature–entropy (T–s)", "Pressure–specific volume (P–v)"),
):
    with st.container(border=True):
        st.markdown("**" + title + "**")
        figure = cycle_figure(r, paths, dome, kind, full_dome=diagram_view == "Full saturation curve")
        st.plotly_chart(figure, use_container_width=True,
                        config={"displaylogo": False, "scrollZoom": False, "modeBarButtonsToRemove": ["toImage"]}, key="plot_" + kind)
st.markdown(
    "**NOTE**\n\n"
    "- **Gray curves:** Saturation dome and dashed isentropic reference.\n"
    "- **Path lines:** The connectors illustrate the modeled processes between states. "
    "The actual paths inside the devices can differ."
)

# Show the governing equations and the numerical mass and energy balance results.
with st.expander("Check the physics · equations and conservation"):
    st.markdown("**Model:** four steady-flow devices, one common refrigerant mass flow, negligible kinetic and potential energy changes, "
                "adiabatic compressor and valve, and constant-pressure heat exchangers. Superheat is acquired inside the evaporator; "
                "subcooling occurs inside the condenser.")
    st.latex(r"\dot Q-\dot W=\dot m(h_{\mathrm{out}}-h_{\mathrm{in}})")
    st.latex(r"s_{2s}=s_1,\quad h_2=h_1+\frac{h_{2s}-h_1}{\eta_c},\quad h_4=h_3")
    st.markdown("**Conservation checks for the current operating point**")
    st.markdown(r"Energy closure: $\dot Q_H-\dot Q_L-\dot W_{\mathrm{in}} = "
                + f"{r.energy_residual_w / 1000:.3e}" + r"\,\mathrm{kW}$ "
                + f"({r.energy_error_percent:.3e}% of condenser heat rejection).")
    st.write(f"Maximum device energy residual: {max(abs(n) for n in r.component_residuals_w):.3e} W.")
    st.markdown(r"Mass balance at each component: $\dot m_{\mathrm{in}} = \dot m_{\mathrm{out}} = "
                + f"{r.mass_flow:.6f}" + r"\,\mathrm{kg\,s^{-1}}$. Residual is zero.")
    st.write(f"Compressor entropy change: s₂ − s₁ = {(r.states[1].s-r.states[0].s)/1000:.6f} kJ kg⁻¹ K⁻¹.")

st.markdown('<div class="footer">FROST LAB <span>Understand the state. Follow the energy. Explain the result.</span></div>', unsafe_allow_html=True)
