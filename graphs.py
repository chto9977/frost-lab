"""Interactive diagrams constructed from real-fluid equilibrium properties."""
from math import ceil, floor, hypot, log10

import plotly.graph_objects as go

BLUE = "#2563eb"
RED = "#e85d75"
INK = "#14243c"

def add_flow_arrow(fig, xs, ys, xtype, ytype, color):
    # Convert to plot coordinates before measuring distance along the path.
    u = [log10(value) for value in xs] if xtype == "log" else xs
    v = [log10(value) for value in ys] if ytype == "log" else ys
    dx = max(u) - min(u) or 1
    dy = max(v) - min(v) or 1
    # Normalize the axes so their different units do not dominate the distance.
    lengths = [hypot((u[i+1]-u[i])/dx, (v[i+1]-v[i])/dy) for i in range(len(u)-1)]
    remaining = sum(lengths) / 2
    # Find the segment halfway along the curve and point the arrow toward its downstream end.
    for i, length in enumerate(lengths):
        if length == 0 or remaining > length:
            remaining -= length
            continue
        fraction = remaining / length
        head_x = u[i] + fraction * (u[i+1] - u[i])
        head_y = v[i] + fraction * (v[i+1] - v[i])
        fig.add_trace(go.Scatter(
            x=[xs[i], 10**head_x if xtype == "log" else head_x],
            y=[ys[i], 10**head_y if ytype == "log" else head_y],
            mode="markers", showlegend=False, hoverinfo="skip",
            marker=dict(symbol="arrow", size=[0, 15], angleref="previous", color=color),
        ))
        break

def log_ticks(bounds):
    low, high = bounds
    decades = range(floor(low), ceil(high) + 1)
    # Fewer labels for a full dome spanning several orders of magnitude.
    multipliers = (1, 2, 5) if high - low <= 3 else (1,)
    stride = max(1, ceil((high - low) / 8))
    values = [
        step * 10.0 ** exponent
        for exponent in decades[::stride]
        for step in multipliers
        if low <= exponent + log10(step) <= high
    ]
    if len(values) < 2:
        # A narrow cycle zoom may lie entirely between two 1–2–5 ticks.
        # Use a round additive step over that small portion of the log axis.
        minimum, maximum = 10**low, 10**high
        rough_step = (maximum - minimum) / 5
        magnitude = 10.0 ** floor(log10(rough_step))
        step = next(n * magnitude for n in (1, 2, 5, 10) if n * magnitude >= rough_step)
        values = [i * step for i in range(ceil(minimum / step), floor(maximum / step) + 1)]
    return dict(
        range=bounds, tickmode="array", tickvals=values,
        ticktext=[f"{value:,.12f}".rstrip("0").rstrip(".") for value in values],
    )

def cycle_figure(result, paths, dome, kind="ph", full_dome=True):
    # Select the properties, units, and axis scales for the requested diagram.
    specs = {
        "ph": (lambda s: s.h / 1000, lambda s: s.p / 1000,
               "Specific enthalpy, <i>h</i> [kJ kg⁻¹]", "Absolute pressure, <i>P</i> [kPa]", "linear", "log"),
        "ts": (lambda s: s.s / 1000, lambda s: s.t - 273.15,
               "Specific entropy, <i>s</i> [kJ kg⁻¹ K⁻¹]", "<i>T</i> [°C]", "linear", "linear"),
        "pv": (lambda s: s.v, lambda s: s.p / 1000,
               "Specific volume, <i>v</i> [m³ kg⁻¹]", "Absolute pressure, <i>P</i> [kPa]", "log", "log"),
    }
    x, y, xlabel, ylabel, xtype, ytype = specs[kind]
    fig = go.Figure()
    # Draw the two saturation boundaries of the liquid–vapor region.
    for branch in ("liquid", "vapor"):
        fig.add_trace(go.Scatter(
            x=[x(s) for s in dome[branch]], y=[y(s) for s in dome[branch]],
            mode="lines", line=dict(color="#c6d3e3", width=1.6),
            fill=None, name="Saturation dome", showlegend=branch == "liquid",
            hovertemplate=xlabel + ": %{x:.4g}<br>" + ylabel + ": %{y:.4g}<extra>Saturation</extra>",
            legendgroup="dome",
        ))
    critical = dome["liquid"][-1]
    if critical.phase == "Critical point":
        fig.add_trace(go.Scatter(
            x=[x(critical)], y=[y(critical)], mode="markers",
            marker=dict(size=7, color="#7d91ab"), showlegend=False,
            hovertemplate="Critical point<extra></extra>",
        ))
    styles = {
        "compressor": ("Compressor endpoints · illustrative", RED, "dot"),
        "condenser": ("Condenser · constant pressure", "#eb8b9b", "solid"),
        "valve": ("Valve · constant-enthalpy locus", "#9c83d7", "dash"),
        "evaporator": ("Evaporator · constant pressure", BLUE, "solid"),
        "ideal": ("Isentropic compression reference", "#51657e", "dash"),
    }
    # Draw each process curve and add a flow arrow to the operating path.
    for key in ("compressor", "condenser", "valve", "evaporator", "ideal"):
        if key == "compressor" and result.config.efficiency == 1:
            continue
        name, color, dash = styles[key]
        curve = paths[key]
        xs, ys = [x(s) for s in curve], [y(s) for s in curve]
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines", name=name, line=dict(color=color, width=2.8, dash=dash),
            hovertemplate=xlabel + ": %{x:.4g}<br>" + ylabel + ": %{y:.4g}<extra>" + name + "</extra>",
        ))
        if key != "ideal" or result.config.efficiency == 1:
            add_flow_arrow(fig, xs, ys, xtype, ytype, color)
    # Mark and number every solved state and show its properties on hover.
    for state in result.states:
        color = RED if state.number in ("2", "3") else BLUE
        fig.add_trace(go.Scatter(
            x=[x(state)], y=[y(state)], mode="markers", showlegend=False,
            marker=dict(size=10, color=color, line=dict(width=2, color="white")),
            hovertemplate=(
                "<b>State " + state.number + " · " + state.location + "</b><br>"
                + f"P = {state.p / 1000:.2f} kPa<br>T = {state.t - 273.15:.2f} °C<br>"
                + f"h = {state.h / 1000:.3f} kJ kg⁻¹<br>s = {state.s / 1000:.4f} kJ kg⁻¹ K⁻¹"
                + "<extra></extra>"
            ),
        ))
        offsets = {"1": (15, -16), "2": (14, 17), "3": (-14, 17), "4": (-15, -16)}
        dx, dy = offsets[state.number]
        fig.add_annotation(
            x=log10(x(state)) if xtype == "log" else x(state),
            y=log10(y(state)) if ytype == "log" else y(state),
            text=f"<b>{state.number}</b>", showarrow=False, xshift=dx, yshift=dy,
            bgcolor="white", borderpad=2, font=dict(size=17, color=INK),
        )
    # Mark the ideal compressor outlet separately for comparison.
    ideal = result.ideal_outlet
    fig.add_trace(go.Scatter(
        x=[x(ideal)], y=[y(ideal)], mode="markers+text", text=["2s"],
        textposition="bottom right", textfont=dict(size=14, color="#51657e"),
        marker=dict(size=8, symbol="diamond-open", color="#51657e"),
        name="Ideal outlet 2s", showlegend=False,
    ))
    fig.update_layout(
        height=485, margin=dict(l=82, r=34, t=25, b=58),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", color=INK, size=15),
        showlegend=False, hovermode="closest", dragmode="pan",
        xaxis=dict(title=xlabel, type=xtype, gridcolor="#edf1f7", zeroline=False, automargin=True),
        yaxis=dict(title=ylabel, type=ytype, gridcolor="#edf1f7", zeroline=False, automargin=True),
    )
    visible = [*result.states, ideal]
    # Collect all process samples so the plot bounds include curves as well as endpoints.
    for curve in paths.values():
        visible.extend(curve)
    if full_dome:
        visible.extend(dome["liquid"])
        visible.extend(dome["vapor"])
    # Set padded bounds and readable ticks for each axis.
    for update_axis, coordinate, axis_type in (
        (fig.update_xaxes, x, xtype), (fig.update_yaxes, y, ytype),
    ):
        values = [coordinate(state) for state in visible]
        if axis_type == "log":
            values = [log10(value) for value in values]
        low, high = min(values), max(values)
        padding = max(0.08 * (high - low), 0.08 if axis_type == "log" else 1e-5)
        bounds = [low - padding, high + padding]
        update_axis(**(log_ticks(bounds) if axis_type == "log" else {"range": bounds}))
    return fig

