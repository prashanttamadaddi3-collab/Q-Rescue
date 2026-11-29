"""
Interactive mapping module for Q-Rescue using Folium and OpenStreetMap.
Focuses on the Krishna River flood corridor in Belagavi District:
- Visualizes highly flooded villages along Krishna river (Kallol, Yadur, Manjari, Shirguppi, Hulagabali, Kudachi, etc.)
- Visualizes designated elevated safe relief shelters / Ganji Kendras (Chikkodi, Kabbur, Athani, Raybag, Kagwad)
- Draws river course polyline and dynamic evacuation route vectors connecting flooded villages to safe shelters.
"""

import math
import folium
from folium import plugins
import pandas as pd
from typing import Optional, List, Dict, Any, Tuple

# Map marker color mapping for flood hazards
FOLIUM_COLOR_MAP = {
    "Critical": "red",
    "High": "orange",
    "Medium": "beige",
    "Low": "green"
}

HEX_COLOR_MAP = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Medium": "#F59E0B",
    "Low": "#10B981"
}

# Belagavi District Centers
BELAGAVI_CENTER = [16.18, 74.78]
KRISHNA_CORRIDOR_CENTER = [16.63, 74.80]

BELAGAVI_DEOC_BASE = {
    "name": "Belagavi Central Emergency Operations Centre (DEOC)",
    "lat": 15.8497,
    "lon": 74.4977
}

# Geographic course of Krishna River flowing through northern Belagavi district
KRISHNA_RIVER_COURSE = [
    [16.675, 74.520],  # Entry from Maharashtra (near Jugul)
    [16.645, 74.565],  # Near Ingali
    [16.595, 74.575],  # Near Manjari
    [16.570, 74.610],  # Confluence with Dudhganga at Kallol
    [16.585, 74.650],  # Chandur stretch
    [16.592, 74.673],  # Yadur temple curve
    [16.635, 74.720],  # Northward curve
    [16.678, 74.764],  # Ugar Khurd
    [16.660, 74.810],  # Meander towards Kudachi
    [16.638, 74.850],  # Kudachi railway bridge
    [16.670, 74.870],  # Bend towards Shirguppi
    [16.712, 74.881],  # Shirguppi riverbank
    [16.754, 74.925],  # Hulagabali loop
    [16.720, 74.955],  # Downstream loop
    [16.694, 74.965],  # Darur
    [16.648, 75.021],  # Satti
    [16.620, 75.110],  # Exiting towards Bagalkot border
]

# Designated High-Ground Safe Relief Shelters (Ganji Kendras) in Belagavi District
HIGH_GROUND_SAFE_SHELTERS = [
    {
        "shelter_id": "SHELTER-CKD-01",
        "shelter_name": "Chikkodi High Ground Relief Camp (Polytechnic & PU Grounds)",
        "taluk": "Chikkodi",
        "lat": 16.4350,
        "lon": 74.5950,
        "elevation_m": 683,
        "capacity": 4500,
        "current_occupancy": 450,
        "elevation_advantage": "+145m above Krishna riverbed. Elevated plateau with zero flood record.",
        "facilities": "Medical Camp, 20 Sanitation Units, 4 Water Tankers, Emergency Kitchen, Helipad",
        "access_route": "SH-12 High Ridge Highway (Flood-free corridor)"
    },
    {
        "shelter_id": "SHELTER-CKD-02",
        "shelter_name": "Kabbur Elevated Community & High School Center",
        "taluk": "Chikkodi",
        "lat": 16.5050,
        "lon": 74.6780,
        "elevation_m": 645,
        "capacity": 2800,
        "current_occupancy": 200,
        "elevation_advantage": "+103m above river level. Fast reception center for Kallol & Yadur evacuees.",
        "facilities": "First Aid Station, Power Generators, Clean Drinking Water, Dry Rations",
        "access_route": "Kabbur-Yadur Link Road (High embankment route)"
    },
    {
        "shelter_id": "SHELTER-ATH-01",
        "shelter_name": "Athani Central Safe Camp (Municipal Stadium & Model School)",
        "taluk": "Athani",
        "lat": 16.7360,
        "lon": 75.0640,
        "elevation_m": 590,
        "capacity": 5500,
        "current_occupancy": 600,
        "elevation_advantage": "+68m above Krishna riverbed. Major municipal safe zone outside flood contours.",
        "facilities": "100-Bed Field Hospital, 30 Sanitation Vans, Helicopter Landing Pad, Food Grain Godown",
        "access_route": "SH-72 Athani-Bijapur Highway (All-weather elevated road)"
    },
    {
        "shelter_id": "SHELTER-KAG-01",
        "shelter_name": "Kagwad High School Safe Haven",
        "taluk": "Kagwad",
        "lat": 16.7020,
        "lon": 74.7250,
        "elevation_m": 578,
        "capacity": 3200,
        "current_occupancy": 250,
        "elevation_advantage": "+53m elevation gain. Well-drained upland plateau overlooking northern Krishna bank.",
        "facilities": "Primary Health Centre, Hot Meal Kitchen, Mobile Power Supply",
        "access_route": "Miraj-Athani State Highway"
    },
    {
        "shelter_id": "SHELTER-RAY-01",
        "shelter_name": "Raybag APMC Elevated Safe Shelter Complex",
        "taluk": "Raybag",
        "lat": 16.4880,
        "lon": 74.7810,
        "elevation_m": 570,
        "capacity": 4000,
        "current_occupancy": 350,
        "elevation_advantage": "+40m above Krishna floodplain. Concrete covered APMC godown facility.",
        "facilities": "Bulk Grain Storage, Direct Railway/Road Connectivity, Medical Dispensary",
        "access_route": "Raybag-Kudachi Elevated Road"
    },
    {
        "shelter_id": "SHELTER-RAY-02",
        "shelter_name": "Harugeri Safe Evacuation Center",
        "taluk": "Raybag",
        "lat": 16.5450,
        "lon": 74.8780,
        "elevation_m": 582,
        "capacity": 2500,
        "current_occupancy": 120,
        "elevation_advantage": "+52m above riverbed. Serves Kudachi and Diggewadi evacuees.",
        "facilities": "Emergency Medical Clinic, 2 Water Tankers, Dry Shelter Beds",
        "access_route": "Harugeri-Kudachi Main Road"
    }
]

def calculate_haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two GPS coordinates in kilometers."""
    R = 6371.0  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0)**2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(R * c, 1)

def find_optimal_shelter_for_location(loc_lat: float, loc_lon: float, loc_elev: float, 
                                      shelters: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Find the closest elevated safe shelter with positive elevation clearance.
    Returns matched shelter dictionary with distance and elevation gain.
    """
    if shelters is None:
        shelters = HIGH_GROUND_SAFE_SHELTERS
        
    best_shelter = None
    min_dist = float("inf")
    
    for s in shelters:
        dist = calculate_haversine_distance(loc_lat, loc_lon, s["lat"], s["lon"])
        # Road factor roughly 1.25x haversine
        road_dist = round(dist * 1.25, 1)
        elev_gain = int(s["elevation_m"] - loc_elev)
        
        # Prefer shelters with positive elevation gain and minimum road distance
        score = road_dist - (max(0, elev_gain) * 0.05)
        if score < min_dist:
            min_dist = score
            best_shelter = s.copy()
            best_shelter["road_distance_km"] = road_dist
            best_shelter["elevation_gain_m"] = elev_gain
            best_shelter["est_transit_time_mins"] = int(road_dist * 1.8 + 10)
            
    return best_shelter or shelters[0]

def generate_evacuation_shift_plan(locations_df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a comprehensive evacuation shift plan matching every flood-threatened village
    to its optimal high-ground safe shelter.
    """
    plan_records = []
    
    for _, row in locations_df.iterrows():
        risk = str(row.get("predicted_risk_level", row.get("flood_risk_label", "Low")))
        loc_name = str(row.get("location_name", "Village"))
        taluk = str(row.get("taluk", "Belagavi"))
        pop = int(row.get("population", 10000))
        elev = float(row.get("elevation_m", 540.0))
        lat = float(row.get("latitude", 16.0))
        lon = float(row.get("longitude", 74.5))
        
        # Check if Krishna river village
        is_krishna = any(k in loc_name.lower() or k in taluk.lower() 
                         for k in ["kallol", "yadur", "manjari", "ingali", "chandur", "shirguppi", 
                                   "hulagabali", "darur", "satti", "kudachi", "diggewadi", "alagawadi", "ugar"])
        river_basin = "Krishna River Basin" if is_krishna else f"{taluk} Watershed"
        
        # Determine population requiring shifting based on hazard severity
        if risk == "Critical":
            shift_ratio = 0.65  # 65% of population needs immediate evacuation
            urgency = "IMMEDIATE EVACUATION (Red Alert)"
        elif risk == "High":
            shift_ratio = 0.35  # 35% vulnerable population evacuated
            urgency = "PRE-EMPTIVE SHIFT (Orange Alert)"
        elif risk == "Medium":
            shift_ratio = 0.10  # 10% special needs / elderly shifted
            urgency = "ADVISORY SHIFT (Yellow Watch)"
        else:
            shift_ratio = 0.0
            urgency = "STANDBY / SAFE (Green)"
            
        pop_to_shift = int(pop * shift_ratio)
        
        # Find assigned high-ground safe shelter
        shelter_info = find_optimal_shelter_for_location(lat, lon, elev)
        
        # Number of 40-seater transport buses / army trucks needed
        buses_needed = max(0, math.ceil(pop_to_shift / 40)) if pop_to_shift > 0 else 0
        
        plan_records.append({
            "location_id": row.get("location_id", ""),
            "location_name": loc_name,
            "taluk": taluk,
            "river_basin": river_basin,
            "flood_risk": risk,
            "village_elevation_m": int(elev),
            "population_total": pop,
            "population_to_shift": pop_to_shift,
            "assigned_safe_shelter": shelter_info["shelter_name"],
            "shelter_elevation_m": shelter_info["elevation_m"],
            "elevation_safety_gain_m": shelter_info.get("elevation_gain_m", 50),
            "evacuation_distance_km": shelter_info.get("road_distance_km", 12.0),
            "transit_time_mins": shelter_info.get("est_transit_time_mins", 25),
            "transport_vehicles_needed": buses_needed,
            "shelter_capacity": shelter_info["capacity"],
            "access_highway": shelter_info["access_route"],
            "evacuation_urgency": urgency
        })
        
    df_plan = pd.DataFrame(plan_records)
    # Sort priority: Critical first, then High
    risk_order = {"Critical": 1, "High": 2, "Medium": 3, "Low": 4}
    df_plan["sort_key"] = df_plan["flood_risk"].map(lambda x: risk_order.get(x, 5))
    df_plan = df_plan.sort_values(by=["sort_key", "population_to_shift"], ascending=[True, False]).drop(columns=["sort_key"])
    return df_plan.reset_index(drop=True)

def generate_flood_risk_map(df: pd.DataFrame, 
                            risk_col: str = "flood_risk_label",
                            selected_risks: Optional[List[str]] = None,
                            allocations_df: Optional[pd.DataFrame] = None,
                            focus_krishna: bool = False,
                            show_shelters: bool = True,
                            show_evacuation_routes: bool = True,
                            show_river_course: bool = True) -> folium.Map:
    """
    Generate an interactive Folium map of Belagavi District with:
    1. Highly flooded villages (Critical/High hazard) especially along Krishna River.
    2. Less prominent/elevated safe shelters for shifting people.
    3. Evacuation route vectors connecting flooded villages to safe shelters.
    4. Krishna River polyline trace.
    """
    # Center map on Krishna corridor if requested, else full Belagavi
    center_coords = KRISHNA_CORRIDOR_CENTER if focus_krishna else BELAGAVI_CENTER
    zoom_val = 10 if focus_krishna else 9
    
    m = folium.Map(
        location=center_coords,
        zoom_start=zoom_val,
        tiles="OpenStreetMap",
        control_scale=True
    )
    
    # Feature Groups for clean layer control
    fg_flooded = folium.FeatureGroup(name="⚠️ Flooded Localities & Risk Levels", show=True)
    fg_shelters = folium.FeatureGroup(name="🟢 High-Ground Safe Shelters (Ganji Kendras)", show=show_shelters)
    fg_routes = folium.FeatureGroup(name="➔ Evacuation Routes to Shelters", show=show_evacuation_routes)
    fg_river = folium.FeatureGroup(name="🌊 Krishna River Course", show=show_river_course)
    
    # 1. Add Krishna River Course Polyline
    if show_river_course:
        river_popup_html = """
        <div style="font-family: sans-serif; min-width: 200px;">
            <h4 style="color: #0284C7; margin: 0 0 4px 0;">🌊 Krishna River Corridor</h4>
            <p style="margin: 0; font-size: 12px; color: #334155;">
                Major flood-carrier river in northern Belagavi. Submerges low-lying villages (Kallol, Yadur, 
                Shirguppi, Kudachi) during peak monsoon release from Koyna / Rajapur weirs.
            </p>
        </div>
        """
        folium.PolyLine(
            locations=KRISHNA_RIVER_COURSE,
            color="#0284C7",
            weight=5,
            opacity=0.85,
            popup=folium.Popup(river_popup_html, max_width=280),
            tooltip="Krishna River Flood Channel"
        ).add_to(fg_river)
        
    # 2. Add Belagavi Central DEOC Base Marker
    base_html = f"""
    <div style="font-family: sans-serif; min-width: 220px;">
        <h4 style="color: #0284C7; margin-bottom: 4px;">📍 {BELAGAVI_DEOC_BASE['name']}</h4>
        <p style="margin: 0; font-size: 12px;"><b>Role:</b> Central Disaster Command & Dispatch Depot</p>
        <p style="margin: 0; font-size: 11px; color: #64748B;">Coordinates: 15.8497° N, 74.4977° E</p>
    </div>
    """
    folium.Marker(
        location=[BELAGAVI_DEOC_BASE["lat"], BELAGAVI_DEOC_BASE["lon"]],
        tooltip="Belagavi Central Rescue Base (DEOC)",
        popup=folium.Popup(base_html, max_width=300),
        icon=folium.Icon(color="blue", icon="shield", prefix="fa")
    ).add_to(m)

    # Filter dataframe by selected risk levels
    filtered_df = df.copy()
    if selected_risks:
        filtered_df = filtered_df[filtered_df[risk_col].isin(selected_risks)]

    # Merge allocation info if available
    alloc_dict = {}
    if allocations_df is not None and not allocations_df.empty:
        for _, a_row in allocations_df.iterrows():
            alloc_dict[a_row["location_id"]] = a_row.to_dict()

    # 3. Add Location Markers & Evacuation Shift Vectors
    for _, row in filtered_df.iterrows():
        lat = float(row.get("latitude", 0))
        lon = float(row.get("longitude", 0))
        if lat == 0 or lon == 0:
            continue
            
        risk = str(row.get(risk_col, "Low"))
        hex_color = HEX_COLOR_MAP.get(risk, "#3B82F6")
        
        loc_id = row.get("location_id", "")
        loc_name = row.get("location_name", "Location")
        taluk = row.get("taluk", "Belagavi")
        rainfall = row.get("rainfall_mm", "N/A")
        water_level = row.get("river_water_level_m", "N/A")
        elevation = row.get("elevation_m", 540)
        population = row.get("population", "N/A")
        dist = row.get("distance_to_rescue_base_km", "N/A")
        
        # Check if Krishna river village
        is_krishna = any(k in loc_name.lower() or k in taluk.lower() 
                         for k in ["kallol", "yadur", "manjari", "ingali", "chandur", "shirguppi", 
                                   "hulagabali", "darur", "satti", "kudachi", "diggewadi", "alagawadi", "ugar"])
        
        # Find matching safe shelter for evacuation
        shelter_match = find_optimal_shelter_for_location(lat, lon, float(elevation))
        
        # QAOA allocation details
        alloc_html = ""
        if loc_id in alloc_dict:
            a_info = alloc_dict[loc_id]
            alloc_html = f"""
            <hr style="margin: 6px 0;"/>
            <div style="background: #1E293B; color: #F8FAFC; padding: 6px; border-radius: 4px; font-size: 11px;">
                <b>🚀 QAOA Dispatch:</b> Teams: {a_info.get('teams_allocated', 0)} | Boats: {a_info.get('boats_allocated', 0)}<br/>
                Ambulances: {a_info.get('ambulances_allocated', 0)} | Food Rations: {a_info.get('food_allocated', 0)}
            </div>
            """
            
        pop_str = f"{int(population):,}" if isinstance(population, (int, float)) else str(population)
        
        # Evacuation shifting notice inside popup
        evac_html = ""
        if risk in ["Critical", "High"]:
            pop_num = int(population) if isinstance(population, (int, float)) else 10000
            evac_pop = int(pop_num * (0.65 if risk == "Critical" else 0.35))
            buses = math.ceil(evac_pop / 40)
            evac_html = f"""
            <div style="margin-top: 6px; background-color: #064E3B; border-left: 3px solid #10B981; padding: 6px; border-radius: 3px; font-size: 11px; color: #ECFDF5;">
                <b>🛡️ Designated Safe Evacuation Shelter:</b><br/>
                <b>Target:</b> {shelter_match['shelter_name']}<br/>
                <b>Safety Elevation Gain:</b> +{shelter_match.get('elevation_gain_m', 50)} m above flood level<br/>
                <b>Distance / Transit:</b> {shelter_match.get('road_distance_km', 12)} km (~{shelter_match.get('est_transit_time_mins', 25)} mins)<br/>
                <b>Evacuees to Shift:</b> {evac_pop:,} people ({buses} buses/trucks)
            </div>
            """
            
        river_badge = '<span style="background:#0284C7; color:white; padding:1px 5px; border-radius:3px; font-size:10px;">KRISHNA BASIN</span>' if is_krishna else ''
        
        popup_html = f"""
        <div style="font-family: sans-serif; min-width: 250px; font-size: 12px; line-height: 1.4;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <h4 style="margin: 0; color: {hex_color};">⚠️ {loc_name} ({taluk})</h4>
                {river_badge}
            </div>
            <div style="display: inline-block; background-color: {hex_color}; color: white; padding: 2px 6px; border-radius: 3px; font-weight: bold; margin-bottom: 6px;">
                {risk.upper()} FLOOD HAZARD
            </div>
            <p style="margin: 2px 0;"><b>Rainfall:</b> {rainfall} mm | <b>River Gauge:</b> {water_level} m</p>
            <p style="margin: 2px 0;"><b>Elevation:</b> {elevation} m AMSL (Low-lying riverbank)</p>
            <p style="margin: 2px 0;"><b>Population:</b> {pop_str}</p>
            {evac_html}
            {alloc_html}
        </div>
        """
        
        # Render Circle Marker for location
        folium.CircleMarker(
            location=[lat, lon],
            radius=11 if risk == "Critical" else (9 if risk == "High" else 7),
            popup=folium.Popup(popup_html, max_width=340),
            tooltip=f"{loc_name} ({taluk}): {risk} Risk - Elev: {elevation}m",
            color=hex_color,
            fill=True,
            fill_color=hex_color,
            fill_opacity=0.88,
            weight=2
        ).add_to(fg_flooded)
        
        # 4. If High or Critical Risk, draw an Evacuation Route Vector to its safe shelter
        if show_evacuation_routes and risk in ["Critical", "High"]:
            route_coords = [[lat, lon], [shelter_match["lat"], shelter_match["lon"]]]
            route_popup_html = f"""
            <div style="font-family: sans-serif; font-size: 11px; min-width: 210px;">
                <b>➔ Evacuation Shift Corridor:</b><br/>
                From: <b>{loc_name}</b> (Elev: {elevation}m, {risk} Flood)<br/>
                To Safe Shelter: <b>{shelter_match['shelter_name']}</b><br/>
                Distance: <b>{shelter_match.get('road_distance_km', 12)} km</b><br/>
                Elevation Safety Gain: <b>+{shelter_match.get('elevation_gain_m', 50)} m above riverbed</b><br/>
                Est. Transit Time: <b>~{shelter_match.get('est_transit_time_mins', 25)} mins</b>
            </div>
            """
            folium.PolyLine(
                locations=route_coords,
                color="#10B981" if risk == "High" else "#EF4444",
                weight=3,
                dash_array="6, 6",
                opacity=0.75,
                popup=folium.Popup(route_popup_html, max_width=280),
                tooltip=f"Evacuation Corridor: {loc_name} ➔ {shelter_match['shelter_name']}"
            ).add_to(fg_routes)

    # 5. Add Designated High-Ground Safe Relief Shelters (Ganji Kendras)
    if show_shelters:
        for s in HIGH_GROUND_SAFE_SHELTERS:
            avail_beds = s["capacity"] - s["current_occupancy"]
            shelter_html = f"""
            <div style="font-family: sans-serif; min-width: 260px; font-size: 12px; line-height: 1.4;">
                <div style="display: inline-block; background-color: #10B981; color: white; padding: 2px 6px; border-radius: 3px; font-weight: bold; margin-bottom: 4px;">
                    🟢 DESIGNATED SAFE RELIEF SHELTER
                </div>
                <h4 style="margin: 2px 0 6px 0; color: #10B981;">🏛️ {s['shelter_name']}</h4>
                <p style="margin: 2px 0;"><b>Taluk:</b> {s['taluk']} | <b>Elevation:</b> <span style="color:#10B981; font-weight:bold;">{s['elevation_m']} m AMSL</span></p>
                <p style="margin: 2px 0;"><b>Safety Advantage:</b> {s['elevation_advantage']}</p>
                <p style="margin: 2px 0;"><b>Capacity:</b> {s['capacity']:,} people (Available Beds: <b>{avail_beds:,}</b>)</p>
                <p style="margin: 2px 0;"><b>Access Highway:</b> {s['access_route']}</p>
                <div style="margin-top: 6px; background-color: #1E293B; color: #CBD5E1; padding: 5px; border-radius: 3px; font-size: 11px;">
                    <b>Facilities:</b> {s['facilities']}
                </div>
            </div>
            """
            folium.Marker(
                location=[s["lat"], s["lon"]],
                tooltip=f"Safe Shelter: {s['shelter_name']} (Elev: {s['elevation_m']}m, Cap: {s['capacity']})",
                popup=folium.Popup(shelter_html, max_width=320),
                icon=folium.Icon(color="green", icon="campground", prefix="fa")
            ).add_to(fg_shelters)

    # Add all feature groups to map
    fg_river.add_to(m)
    fg_routes.add_to(m)
    fg_shelters.add_to(m)
    fg_flooded.add_to(m)
    
    # Layer control toggle
    folium.LayerControl(position="topright", collapsed=False).add_to(m)

    # 6. Comprehensive Legend
    legend_html = """
    <div style="
        position: fixed; 
        bottom: 25px; right: 25px; width: 235px; height: 215px; 
        background-color: #1E293B; border: 2px solid #334155; 
        border-radius: 8px; z-index: 9999; font-size: 11px; color: #F8FAFC;
        padding: 10px; font-family: sans-serif; box-shadow: 0 4px 10px rgba(0,0,0,0.5);
    ">
        <b>🚨 Belagavi Disaster & Evacuation Legend</b><br/>
        <div style="margin-top: 6px;"><i class="fa fa-circle" style="color: #EF4444;"></i> <b>Critical Submerged Village</b> (Riverbank)</div>
        <div style="margin-top: 3px;"><i class="fa fa-circle" style="color: #F97316;"></i> <b>High Risk Alert Zone</b></div>
        <div style="margin-top: 3px;"><i class="fa fa-circle" style="color: #F59E0B;"></i> <b>Medium Watch Area</b></div>
        <div style="margin-top: 3px;"><i class="fa fa-circle" style="color: #10B981;"></i> <b>Low Risk / Safe Locality</b></div>
        <div style="margin-top: 4px;"><i class="fa fa-campground" style="color: #10B981;"></i> <b>Elevated Safe Relief Shelter</b> (High ground)</div>
        <div style="margin-top: 4px;"><span style="color:#10B981; font-weight:bold;">- - - ➔</span> <b>Evacuation Shift Route</b></div>
        <div style="margin-top: 4px;"><span style="color:#0284C7; font-weight:bold;">━━━━</span> <b>Krishna River Channel</b></div>
        <div style="margin-top: 4px;"><i class="fa fa-shield" style="color: #0284C7;"></i> <b>Belagavi DEOC Headquarters</b></div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    
    return m
