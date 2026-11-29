"""
Interactive Flood Risk Map & Evacuation Shelter Dispatch for Belagavi District.
Focuses on the Krishna River flood corridor, depicting:
- Highly flooded low-lying villages (Kallol, Yadur, Manjari, Shirguppi, Hulagabali, Kudachi, etc.)
- Less prominent / high-ground safe relief shelters (Chikkodi, Kabbur, Athani, Raybag, Kagwad)
- Dynamic evacuation routes showing where and how to shift vulnerable populations.
"""

import streamlit as st
import pandas as pd
from streamlit_folium import st_folium
from src.database import get_latest_observations
from src.authentication import render_auth_sidebar
from src.map_utils import (
    generate_flood_risk_map, 
    generate_evacuation_shift_plan,
    HIGH_GROUND_SAFE_SHELTERS, 
    BELAGAVI_DEOC_BASE
)

st.set_page_config(page_title="Risk Map & Evacuation | Q-Rescue", page_icon="🗺️", layout="wide")
render_auth_sidebar()

st.title("🗺️ Belagavi Flood Risk & Evacuation Shelter Dispatch Map")
st.caption("Geospatial decision-support focusing on the Krishna River Flood Corridor & High-Ground Safe Shelters (Ganji Kendras).")

# Load observation telemetry
obs_df = get_latest_observations()

if obs_df.empty:
    st.warning("⚠️ No location coordinates available in the database. Please seed data in Data Management.")
    st.stop()

# Interactive Filter & Corridor Focus Bar
st.markdown("### 🎛️ Operational Map Controls")

c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 1])

with c_ctrl1:
    focus_krishna = st.checkbox(
        "🌊 **Focus on Krishna River Flood Corridor (Chikkodi, Athani, Raybag, Kagwad)**", 
        value=True,
        help="Zooms into the critical flood-inundated villages along the Krishna river and their assigned high-ground shelters."
    )
    selected_risks = st.multiselect(
        "Filter Flood Severity Levels", 
        ["Critical", "High", "Medium", "Low"], 
        default=["Critical", "High", "Medium", "Low"]
    )

with c_ctrl2:
    all_taluks = ["All Taluks"] + sorted(list(obs_df["taluk"].unique()))
    selected_taluk = st.selectbox("Filter Taluk", all_taluks)
    show_shelters = st.checkbox("Show Safe Relief Shelters (High Ground)", value=True)

with c_ctrl3:
    show_routes = st.checkbox("Show Evacuation Shift Corridors", value=True)
    show_river = st.checkbox("Show Krishna River Channel", value=True)
    include_alloc = st.checkbox("Overlay Latest QAOA Allocations", value=True)

# Prepare filtered dataframe
filtered_df = obs_df.copy()

if focus_krishna:
    # Filter to Krishna river taluks: Chikkodi, Athani, Raybag, Kagwad
    filtered_df = filtered_df[filtered_df["taluk"].isin(["Chikkodi", "Athani", "Raybag", "Kagwad"])]

if selected_taluk != "All Taluks":
    filtered_df = filtered_df[filtered_df["taluk"] == selected_taluk]

# Check if allocation results exist in session state
alloc_df = None
if include_alloc and "last_optimization_results" in st.session_state:
    alloc_df = st.session_state["last_optimization_results"]["allocation_df"]

# Compute Summary Metrics for Evacuation & Shifting
crit_villages = filtered_df[filtered_df["flood_risk_label"] == "Critical"]
high_villages = filtered_df[filtered_df["flood_risk_label"] == "High"]
crit_pop = crit_villages["population"].sum()
high_pop = high_villages["population"].sum()

# Evacuation shift targets: 65% of Critical + 35% of High
target_shift_pop = int(crit_pop * 0.65 + high_pop * 0.35)
total_shelter_capacity = sum(s["capacity"] for s in HIGH_GROUND_SAFE_SHELTERS)
buses_needed = (target_shift_pop + 39) // 40

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(
        "Critically Flooded River Villages", 
        len(crit_villages), 
        delta="Submerged Riverbanks", 
        delta_color="inverse"
    )
with m2:
    st.metric(
        "High Risk Warning Zones", 
        len(high_villages), 
        delta="Immediate Watch", 
        delta_color="inverse"
    )
with m3:
    st.metric(
        "Population Requiring Evacuation Shift", 
        f"{target_shift_pop:,}", 
        delta=f"Needs ~{buses_needed} Transit Vehicles",
        delta_color="off"
    )
with m4:
    st.metric(
        "Available Safe Shelter Capacity", 
        f"{total_shelter_capacity:,}", 
        delta="High-Ground Relief Centers", 
        delta_color="normal"
    )

st.markdown("---")

# Generate and Render Folium Map
folium_map = generate_flood_risk_map(
    df=filtered_df,
    risk_col="flood_risk_label",
    selected_risks=selected_risks,
    allocations_df=alloc_df,
    focus_krishna=focus_krishna,
    show_shelters=show_shelters,
    show_evacuation_routes=show_routes,
    show_river_course=show_river
)

st_folium(folium_map, width="100%", height=660)

st.markdown("""
<div style="background-color: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 12px; margin-top: 10px; font-size: 0.88rem; color: #CBD5E1;">
    💡 <b>Interactive Map Guide:</b><br/>
    • <b>Red/Orange Circle Markers:</b> Inundated riverfront villages (e.g. Kallol, Yadur, Shirguppi, Kudachi) located at low elevations (520m–540m).<br/>
    • <b>Green Campground Pins:</b> Designated <b>High-Ground Safe Relief Shelters</b> (e.g. Chikkodi Polytechnic at 683m, Athani Stadium at 590m) with 40m–145m elevation clearance.<br/>
    • <b>Dashed Vectors (<span style="color:#10B981;">- - - ➔</span>):</b> Direct evacuation corridors connecting flooded villages to their closest assigned safe shelter.<br/>
    • <b>Blue Channel (<span style="color:#0284C7;">━━━━</span>):</b> Flow path of the Krishna River through northern Belagavi.
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Dedicated Evacuation Shifting Plan Section
st.subheader("📋 Priority Evacuation & Safe Shelter Shifting Plan")
st.markdown("""
This action plan details where and how residents from low-lying Krishna river villages should be shifted to elevated, 
flood-resilient shelters outside the inundation zone:
""")

# Generate evacuation plan dataframe
evac_plan_df = generate_evacuation_shift_plan(filtered_df)

# Filter table display to villages needing evacuation
display_evac = evac_plan_df[evac_plan_df["population_to_shift"] > 0].copy()

if not display_evac.empty:
    cols_view = [
        "location_name", "taluk", "flood_risk", "village_elevation_m",
        "population_to_shift", "assigned_safe_shelter", "shelter_elevation_m",
        "elevation_safety_gain_m", "evacuation_distance_km", "transit_time_mins",
        "transport_vehicles_needed", "access_highway", "evacuation_urgency"
    ]
    
    table_show = display_evac[cols_view].copy()
    table_show.columns = [
        "Inundated Village", "Taluk", "Flood Hazard", "Village Elev (m)",
        "Evacuees to Shift", "Assigned Safe Shelter", "Shelter Elev (m)",
        "Elevation Gain (+m)", "Distance (km)", "Transit Time (min)",
        "Buses / Trucks Needed", "Evacuation Highway", "Urgency Status"
    ]
    
    st.dataframe(table_show, use_container_width=True, height=400)
    
    # Download Button
    csv_evac = table_show.to_csv(index=False)
    st.download_button(
        label="📥 Download Krishna Basin Evacuation Shifting Plan (CSV)",
        data=csv_evac,
        file_name="Q_Rescue_Krishna_Basin_Evacuation_Plan.csv",
        mime="text/csv",
        use_container_width=True
    )
else:
    st.info("No active locations currently require evacuation under the selected filter criteria.")

st.markdown("---")

# Topographical & Relief Rationale
st.subheader("🏔️ Why These High-Ground Shelters Were Selected")

col_r1, col_r2, col_r3 = st.columns(3)

with col_r1:
    st.markdown("""
    <div style="background-color: #1E293B; border-left: 4px solid #10B981; padding: 12px; border-radius: 4px;">
        <h4 style="margin: 0 0 6px 0; color: #10B981;">Chikkodi Plateau Safe Hub</h4>
        <p style="font-size: 0.85rem; color: #CBD5E1; margin: 0;">
            <b>Elevation:</b> 683 m AMSL<br/>
            <b>Elevation Clearance:</b> <b>+145 meters</b> above the Krishna riverbed at Kallol/Manjari.<br/>
            <b>Advantage:</b> Situated on a basalt plateau completely immune to backwater flooding from Koyna dam releases.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_r2:
    st.markdown("""
    <div style="background-color: #1E293B; border-left: 4px solid #10B981; padding: 12px; border-radius: 4px;">
        <h4 style="margin: 0 0 6px 0; color: #10B981;">Athani Municipal Stadium</h4>
        <p style="font-size: 0.85rem; color: #CBD5E1; margin: 0;">
            <b>Elevation:</b> 590 m AMSL<br/>
            <b>Elevation Clearance:</b> <b>+68 meters</b> above river villages Shirguppi and Hulagabali.<br/>
            <b>Advantage:</b> Contains a 100-bed field hospital, helicopter landing pad, and wide transit access via SH-72.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_r3:
    st.markdown("""
    <div style="background-color: #1E293B; border-left: 4px solid #10B981; padding: 12px; border-radius: 4px;">
        <h4 style="margin: 0 0 6px 0; color: #10B981;">Raybag APMC Complex</h4>
        <p style="font-size: 0.85rem; color: #CBD5E1; margin: 0;">
            <b>Elevation:</b> 570 m AMSL<br/>
            <b>Elevation Clearance:</b> <b>+40 meters</b> above Kudachi and Diggewadi river plains.<br/>
            <b>Advantage:</b> Concrete covered warehouses with direct railway connectivity and bulk food grain storage.
        </p>
    </div>
    """, unsafe_allow_html=True)
