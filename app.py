import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------- 1. VEHICLE DATASET ----------------
def _car(battery_kwh, curb_mass_kg, cd, area_m2, f_r, eta):
    return dict(battery_kwh=battery_kwh, curb_mass_kg=curb_mass_kg, cd=cd,
                area_m2=area_m2, f_r=f_r, eta=eta)

VEHICLES_DB = {
    "Baseline Dummy EV":   _car(45.0, 1215.0, 0.28,  1.98, 0.012, 0.95),
    "Tesla Model 3 RWD":   _car(60.0, 1765.0, 0.219, 2.22, 0.010, 0.96),
    "BYD Atto 3 (60 kWh)": _car(60.5, 1750.0, 0.290, 2.42, 0.012, 0.94),
    "MG4 EV Standard":     _car(51.0, 1655.0, 0.270, 2.28, 0.011, 0.95),
    "Hyundai Ioniq 5 LR":  _car(77.4, 1985.0, 0.288, 2.58, 0.012, 0.95),
}
MODE_SPEEDS = {"Eco": 60.0, "Normal": 80.0, "Sport": 100.0}

# ---------------- 2. PHYSICS ENGINE ----------------
def run_physics_model(vehicle_name, mode, distance_km, payload_kg, wind_mps, heating_on,
                      initial_soc, min_soc, max_time_h, override_speed_kmh=None):
    v = VEHICLES_DB.get(vehicle_name, VEHICLES_DB["Baseline Dummy EV"])
    speed_kmh = override_speed_kmh if override_speed_kmh is not None else MODE_SPEEDS[mode]
    v_ms = speed_kmh / 3.6
    v_rel = max(v_ms - wind_mps, 0.0)  # tailwind positive, headwind negative

    f_roll = v["f_r"] * (v["curb_mass_kg"] + payload_kg) * 9.81
    f_aero = 0.5 * 1.2 * v["cd"] * v["area_m2"] * v_rel ** 2
    aux_w = 1000.0 if heating_on else 210.0
    p_bat_w = (f_roll + f_aero) * v_ms / v["eta"] + aux_w

    time_h = distance_km / speed_kmh
    trip_kwh = p_bat_w * time_h / 1000.0
    e100 = trip_kwh / distance_km * 100.0 if distance_km > 0 else 0.0
    cap = v["battery_kwh"]
    final_soc = initial_soc - trip_kwh / cap * 100.0
    est_range = cap * initial_soc / 100.0 / e100 * 100.0 if e100 > 0 else 0.0
    usable = cap * max(0.0, initial_soc - min_soc) / 100.0
    usable_range = usable / e100 * 100.0 if e100 > 0 else 0.0
    soc_ok = final_soc >= min_soc
    time_ok = time_h <= max_time_h

    return dict(speed_kmh=speed_kmh, f_roll_n=f_roll, f_aero_n=f_aero, p_bat_kw=p_bat_w / 1000.0,
                trip_energy_kwh=trip_kwh, energy_100km=e100, final_soc=max(0.0, final_soc),
                final_soc_raw=final_soc, est_range_km=est_range, usable_range_km=usable_range,
                journey_time_h=time_h, soc_ok=soc_ok, time_ok=time_ok, feasible=soc_ok and time_ok)

# ---------------- 3. PLOTS ----------------
def build_figure(v_name, comp_name, res_sel, res_comp, dist, payload, wind, heating,
                 init_soc, min_soc, max_time):
    args = (dist, payload, wind, heating, init_soc, min_soc, max_time)
    speeds = np.linspace(40, 130, 40)
    a = [run_physics_model(v_name, "Normal", *args, override_speed_kmh=s) for s in speeds]
    b = [run_physics_model(comp_name, "Normal", *args, override_speed_kmh=s) for s in speeds]

    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.15, horizontal_spacing=0.1,
                        subplot_titles=("Consumption (kWh/100 km) vs Speed",
                                        "Usable Range (km) vs Speed",
                                        "State of Charge (%) over Distance",
                                        "Speed Modes Comparison"))
    main = dict(color="#1a73e8", width=3)
    comp = dict(color="#e37400", width=2, dash="dash")

    def line(x, y, name, style, row, col, legend=True):
        fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", line=style,
                                 showlegend=legend), row=row, col=col)

    line(speeds, [r["energy_100km"] for r in a], v_name, main, 1, 1)
    line(speeds, [r["energy_100km"] for r in b], comp_name, comp, 1, 1)
    fig.add_trace(go.Scatter(x=[res_sel["speed_kmh"]], y=[res_sel["energy_100km"]], mode="markers",
                             name="Current Point", marker=dict(color="red", size=10)), row=1, col=1)

    line(speeds, [r["usable_range_km"] for r in a], f"{v_name} range",
         dict(color="#00E676", width=3), 1, 2, False)
    line(speeds, [r["usable_range_km"] for r in b], f"{comp_name} range",
         dict(color="#FF9100", width=2, dash="dash"), 1, 2, False)
    line([40, 130], [dist, dist], "Target Distance", dict(color="orange", dash="dot"), 1, 2)

    d = np.linspace(0, dist, 50)
    for name, res, style in ((v_name, res_sel, main), (comp_name, res_comp, comp)):
        soc = init_soc - res["energy_100km"] * d / 100 / VEHICLES_DB[name]["battery_kwh"] * 100
        line(d, soc, f"{name} SOC", style, 2, 1, False)
    line([0, dist], [min_soc, min_soc], "Min SOC Limit", dict(color="red", dash="dot"), 2, 1)

    modes = list(MODE_SPEEDS)
    out = [run_physics_model(v_name, m, *args) for m in modes]
    fig.add_trace(go.Bar(x=modes, y=[r["trip_energy_kwh"] for r in out],
                         name="Trip Energy (kWh)", marker_color="#2979FF"), row=2, col=2)
    fig.add_trace(go.Bar(x=modes, y=[r["final_soc"] for r in out],
                         name="Arrival SOC (%)", marker_color="#00E676"), row=2, col=2)

    fig.update_layout(template="plotly_dark", paper_bgcolor="#121212", plot_bgcolor="#1E1E1E",
                      height=850, margin=dict(l=40, r=40, t=60, b=120),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0))
    return fig

# ---------------- 4. PRESETS ----------------
KEYS = ["v_sel", "comp_sel", "mode", "dist", "payload", "wind", "heating",
        "init_soc", "min_soc", "max_time"]
DEFAULTS = ("Tesla Model 3 RWD", "Baseline Dummy EV", "Normal", 200.0, 150.0, 0.0, False, 80, 10, 4.0)
PRESETS = {
    "🍃 Calm Motorway": ("Tesla Model 3 RWD", "BYD Atto 3 (60 kWh)", "Normal", 200.0, 150.0, 0.0, False, 100, 10, 4.0),
    "💨 Strong Headwind": ("MG4 EV Standard", "Baseline Dummy EV", "Eco", 150.0, 150.0, -10.0, False, 90, 10, 3.0),
    "🔥 Full Cabin + Heating": ("Hyundai Ioniq 5 LR", "Tesla Model 3 RWD", "Normal", 250.0, 350.0, -3.0, True, 100, 15, 4.0),
    "🚨 Low SOC Stress Test": ("Baseline Dummy EV", "MG4 EV Standard", "Eco", 120.0, 75.0, 5.0, False, 45, 10, 2.0),
    "🔄 Reset Defaults": DEFAULTS,
}

def apply_preset(values):
    for key, value in zip(KEYS, values):
        st.session_state[key] = value

# ---------------- 5. INTERFACE ----------------
st.set_page_config(page_title="EV Motorway Energy & Range Simulator", page_icon="⚡", layout="wide")
for key, value in zip(KEYS, DEFAULTS):
    st.session_state.setdefault(key, value)

st.title("⚡ Interactive EV Motorway Energy & Range Analyzer")
st.caption("Constant-speed engineering simulation based on Wang et al. (2018)")

for col, (label, values) in zip(st.columns(len(PRESETS)), PRESETS.items()):
    col.button(label, on_click=apply_preset, args=(values,))

left, right = st.columns(2)
with left:
    st.subheader("🛠️ Section A - Simulation Parameters")
    v_name = st.selectbox("Primary EV Selection", list(VEHICLES_DB), key="v_sel")
    comp_name = st.selectbox("Comparison EV Selection", list(VEHICLES_DB), key="comp_sel")
    spec = VEHICLES_DB[v_name]
    st.markdown(f"🔋 **Capacity:** {spec['battery_kwh']} kWh | ⚖️ **Curb Mass:** {spec['curb_mass_kg']} kg | "
                f"📐 **C_d:** {spec['cd']} | 🌬️ **Frontal Area:** {spec['area_m2']} m²")
    mode = st.radio("Active Speed / Driving Mode", list(MODE_SPEEDS), key="mode", horizontal=True)
    c1, c2 = st.columns(2)
    dist = c1.number_input("Journey Distance (km)", min_value=1.0, step=10.0, key="dist")
    payload = c2.number_input("Payload Mass (kg)", min_value=0.0, step=25.0, key="payload")
    wind = st.slider("Wind Speed (m/s; Tailwind > 0)", -15.0, 15.0, step=0.5, key="wind")
    heating = st.checkbox("Cabin Heating System (1kW HVAC)", key="heating")
    c3, c4 = st.columns(2)
    init_soc = c3.slider("Initial Pack SOC (%)", 10, 100, key="init_soc")
    min_soc = c4.slider("Safety Margin (Min SOC %)", 5, 30, key="min_soc")
    max_time = st.number_input("Max Journey Time Constraint (hours)", min_value=0.1, step=0.5, key="max_time")

args = (dist, payload, wind, heating, init_soc, min_soc, max_time)
res = run_physics_model(v_name, mode, *args)
res_comp = run_physics_model(comp_name, mode, *args)

with right:
    st.subheader("📊 Section B - Calculated Engineering Results")
    if res["feasible"]:
        st.success("**FEASIBLE TRIP** — all energy and time limits are met.")
    else:
        why = [t for ok, t in ((res["soc_ok"], "Insufficient charge"),
                               (res["time_ok"], "Exceeded time limit")) if not ok]
        st.error("**NON-FEASIBLE TRIP** — " + ", ".join(why))
    share = res["trip_energy_kwh"] / spec["battery_kwh"] * 100
    st.dataframe(pd.DataFrame([
        ["Rolling Resistance Force (Fr)", f"{res['f_roll_n']:.1f} N", "Uses curb mass + payload"],
        ["Aerodynamic Drag Force (Faero)", f"{res['f_aero_n']:.1f} N", "Uses wind-relative airspeed"],
        ["Battery Discharge Power", f"{res['p_bat_kw']:.2f} kW", "Includes auxiliary/HVAC draw"],
        ["Energy Consumption", f"{res['energy_100km']:.2f} kWh/100 km", "Constant-speed motorway"],
        ["Trip Energy Required", f"{res['trip_energy_kwh']:.2f} kWh", f"{share:.1f}% of pack"],
        ["Range to 0% SOC", f"{res['est_range_km']:.1f} km", "Constant speed"],
        ["Range to Min SOC", f"{res['usable_range_km']:.1f} km", f"Safety limit {min_soc}%"],
        ["Travel Time", f"{res['journey_time_h']:.2f} hrs", f"Max allowed {max_time} hrs"],
        ["Arrival SOC", f"{res['final_soc_raw']:.1f} %", f"Minimum {min_soc}%"],
    ], columns=["Parameter", "Value", "Notes"]), hide_index=True)

st.subheader("📈 Section C - Analytics & Visualization")
st.plotly_chart(build_figure(v_name, comp_name, res, res_comp, *args), theme=None)

st.subheader("🧬 Section D - Scenario Comparison")
rows = []
for m in MODE_SPEEDS:
    for label, w in (("No Wind (0 m/s)", 0.0), (f"Active Wind ({wind:.1f} m/s)", wind)):
        r = run_physics_model(v_name, m, dist, payload, w, heating, init_soc, min_soc, max_time)
        rows.append({"Mode": m, "Wind": label, "Speed": f"{r['speed_kmh']:.0f} km/h",
                     "kWh/100km": f"{r['energy_100km']:.1f}",
                     "Trip Energy (kWh)": f"{r['trip_energy_kwh']:.1f}",
                     "Final SOC": f"{r['final_soc_raw']:.1f}%",
                     "Feasible?": "✅ Pass" if r["feasible"] else "❌ Fail"})

passing = [x for x in rows if "Pass" in x["Feasible?"]]
if passing:
    best = min(passing, key=lambda x: float(x["Trip Energy (kWh)"]))
    st.info(f"⭐ **Recommended:** {best['Mode']} mode, {best['Wind']}: {best['Trip Energy (kWh)']} kWh, "
            f"arriving at {best['Final SOC']}.")
else:
    st.warning("🚨 No tested mode meets both the SOC and time limits. Start with more charge, "
               "plan a charging stop, or relax the time limit.")
st.dataframe(pd.DataFrame(rows), hide_index=True)
