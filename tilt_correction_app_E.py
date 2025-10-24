import streamlit as st
import numpy as np
import warnings

# Ignore RuntimeWarnings, especially for numerical stability issues
warnings.filterwarnings('ignore', category=RuntimeWarning)

# --- 1. Utility Functions ---

def normalize_strike_input(strike_input):
    """
    Converts NxxE (+0 to +90) or NxxW (-90 to -0) strike input 
    to 360° azimuth (0-360, where North is 0/360, East is 90).
    """
    if 0 <= strike_input <= 90:
        # NxxE -> 0 to 90
        return strike_input
    elif -90 <= strike_input < 0:
        # NxxW (-90 to -0) -> 270 to 360 (360 + input)
        return 360 + strike_input
    else:
        raise ValueError("Strike must be between -90° (N90W) and +90° (N90E).")


def strike_dip_to_dip_direction(strike_input, dip_angle, quadrant_NS):
    """
    Converts NxxE/W strike, dip angle, and dip quadrant (N/S) 
    to Dip Direction (azimuth) and Dip Angle (radians).
    """
    if not (0 <= dip_angle <= 90):
        raise ValueError("Dip angle must be between 0° and 90°.")
    
    strike_azim = normalize_strike_input(strike_input)
        
    D_ang = np.deg2rad(dip_angle)
    
    # Candidate Dip Directions (perpendicular to strike)
    D_dir_A = (strike_azim + 90) % 360  # Right-hand rule (Strike + 90)
    D_dir_B = (strike_azim - 90) % 360  # Left-hand rule (Strike - 90)
    
    def get_quadrant_NS(angle):
        angle = angle % 360
        # N Quadrant: 270-360 (NW) or 0-90 (NE)
        if 270 < angle <= 360 or 0 <= angle < 90: return "N" 
        # S Quadrant: 90-180 (SE) or 180-270 (SW)
        else: return "S" 

    # Select the Dip Direction that matches the user's N/S quadrant input
    if get_quadrant_NS(D_dir_A) == quadrant_NS:
        D_dir = D_dir_A
    elif get_quadrant_NS(D_dir_B) == quadrant_NS:
        D_dir = D_dir_B
    else:
        # This error should ideally be caught by the user input logic, but serves as a failsafe
        raise ValueError(f"Dip quadrant '{quadrant_NS}' is inconsistent with strike {strike_input}°. Please check input.")

    return np.deg2rad(D_dir), D_ang

def dir_dip_to_normal(D_dir_rad, D_ang_rad):
    """
    Converts Dip Direction and Dip Angle (radians) to a unit normal vector (nx, ny, nz).
    Coordinate system: (x: East, y: North, z: Up)
    """
    nx = -np.sin(D_ang_rad) * np.sin(D_dir_rad)
    ny = -np.sin(D_ang_rad) * np.cos(D_dir_rad)
    nz = np.cos(D_ang_rad)
    return np.array([nx, ny, nz])

def normal_to_dir_dip(n_vec):
    """
    Converts a unit normal vector to Dip Direction and Dip Angle (degrees).
    """
    # Dip Angle: angle with the Z-axis (0,0,1)
    D_ang_rad = np.arccos(n_vec[2])
    # Dip Direction: Azimuth of the projection onto the XY plane (atan2 handles quadrants)
    D_dir_rad = np.arctan2(-n_vec[0], -n_vec[1])
    
    D_ang_final = np.rad2deg(D_ang_rad)
    D_dir_final = np.rad2deg(D_dir_rad)
    
    # Normalize Dip Direction to 0°–360°
    if D_dir_final < 0:
        D_dir_final += 360
    return D_dir_final, D_ang_final

def dir_dip_to_strike_dip_format(D_dir, D_ang):
    """
    Converts Dip Direction and Dip Angle to the conventional Strike (NxxE/W) and Dip (xx°Q) format.
    Strike is always reported starting from N.
    """
    dip = D_ang
    
    # Determine Quadrant (NE, SE, SW, NW)
    if 0 <= D_dir < 90: quadrant = "NE"
    elif 90 <= D_dir < 180: quadrant = "SE"
    elif 180 <= D_dir < 270: quadrant = "SW"
    else: quadrant = "NW"
        
    # Calculate candidate strike azimuths (perpendicular to dip direction)
    strike_azim_A = (D_dir + 90) % 360
    strike_azim_B = (D_dir - 90) % 360
    
    # Select the representative strike (0°–180° range, N-half convention)
    # The convention is to select the strike that corresponds to a northerly component (0-180)
    is_A_north_half = 0 <= strike_azim_A <= 180
    is_B_north_half = 0 <= strike_azim_B <= 180

    if is_A_north_half:
        final_azim = strike_azim_A
    elif is_B_north_half:
        final_azim = strike_azim_B
    else:
        # Fallback for cases where both are in the S-half (should be rare with typical data)
        if abs(strike_azim_A - 180) < abs(strike_azim_B - 180):
             final_azim = strike_azim_A
        else:
             final_azim = strike_azim_B

    # Convert to NxxE/NxxW format (always starting with N)
    if 0 <= final_azim <= 90:
        # 0°–90°: NxxE
        strike_format = f"N{final_azim:.1f}E"
    elif 90 < final_azim <= 180:
        # 90°–180° (SxxW): Expressed as N(180-azim)W
        strike_format = f"N{180 - final_azim:.1f}W"
    elif 180 < final_azim <= 270:
        # 180°–270° (SxxE): Expressed as N(azim-180)W 
        # This condition should logically not be hit if the 0-180 rule is strictly applied above,
        # but is kept for robustness in azimuth handling.
        strike_format = f"N{final_azim - 180:.1f}W"
    else: # 270 < final_azim < 360 (NxxW)
        # 270°–360°: Expressed as N(360-azim)E
        strike_format = f"N{360 - final_azim:.1f}E"
            
    dip_format = f"{dip:.1f}°{quadrant}"
    return strike_format, dip_format

def perform_tilt_correction(S_bed_input, D_ang_bed, Q_bed, S_xla_input, D_ang_xla, Q_xla):
    """
    Performs the tilt correction (un-tilting the bed to horizontal).
    Uses Rodrigues' rotation formula.
    """
    
    # 1. Convert to Normal Vectors
    D_dir_bed, D_ang_bed_rad = strike_dip_to_dip_direction(S_bed_input, D_ang_bed, Q_bed)
    D_dir_xla, D_ang_xla_rad = strike_dip_to_dip_direction(S_xla_input, D_ang_xla, Q_xla)
    n_bed = dir_dip_to_normal(D_dir_bed, D_ang_bed_rad)
    n_xla = dir_dip_to_normal(D_dir_xla, D_ang_xla_rad)

    # 2. Rotation Angle (theta) and Rotation Axis (a)
    theta = D_ang_bed_rad 
    z_vec = np.array([0, 0, 1])
    # Rotation axis a = n_bed x z_vec
    a = np.cross(n_bed, z_vec)
    
    if np.linalg.norm(a) < 1e-6:
        # Bed is already horizontal (Dip Angle = 0°)
        st.warning("The bedding plane is horizontal (Dip Angle 0°), no correction is needed.")
        # Return the original cross-lamina orientation
        S_final_format, D_final_format = dir_dip_to_strike_dip_format(np.rad2deg(D_dir_xla), np.rad2deg(D_ang_xla))
        # Paleocurrent candidates are still calculated from the original dip direction
        pc_A_dir = (np.rad2deg(D_dir_xla) + 90) % 360
        pc_B_dir = (np.rad2deg(D_dir_xla) - 90) % 360
        S_pc_A, _ = dir_dip_to_strike_dip_format(pc_A_dir, 90) 
        S_pc_B, _ = dir_dip_to_strike_dip_format(pc_B_dir, 90)
        return S_final_format, D_final_format, pc_A_dir, pc_B_dir, S_pc_A, S_pc_B

    # Normalize rotation axis
    a = a / np.linalg.norm(a) 

    # 3. Derive Rotation Matrix R using Rodrigues' Formula
    I = np.identity(3)
    # Skew-symmetric matrix K from unit vector a
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    # R = I + sin(theta) * K + (1 - cos(theta)) * K^2
    R = I + np.sin(theta) * K + (1 - np.cos(theta)) * np.dot(K, K)

    # 4. Rotate the Cross-lamina Normal Vector
    n_xla_prime = np.dot(R, n_xla)

    # 5. Convert back to Dip Direction/Angle
    D_dir_final, D_ang_final = normal_to_dir_dip(n_xla_prime)
    S_final_format, D_final_format = dir_dip_to_strike_dip_format(D_dir_final, D_ang_final)

    # Calculate Paleocurrent Candidates (perpendicular to the corrected dip direction)
    paleocurrent_A_dir = (D_dir_final + 90) % 360
    paleocurrent_B_dir = (D_dir_final - 90) % 360
    S_pc_A, _ = dir_dip_to_strike_dip_format(paleocurrent_A_dir, 90) 
    S_pc_B, _ = dir_dip_to_strike_dip_format(paleocurrent_B_dir, 90)

    return S_final_format, D_final_format, D_dir_final, paleocurrent_A_dir, paleocurrent_B_dir, S_pc_A, S_pc_B

# --- 2. Streamlit UI Section ---

st.set_page_config(layout="wide")
st.title("🪨 Geological Tilt Correction Calculator (Paleocurrent Restoration)")
st.markdown("Calculates the original (depositional) orientation of **cross-laminae** or other planar structures by restoring the bedding plane to horizontal.")

st.info("💡 **Strike Input:** Enter North-to-East (NXXE) strikes as a positive value ($\text{+0} \sim \text{+90}$) and North-to-West (NXXW) strikes as a negative value ($\text{-90} \sim \text{-0}$). For **Dip Quadrant**, select **North (N)** or **South (S)**.")

# Input Form
st.header("1. Current Bedding Plane Orientation (Used to define the rotation axis)")
col1, col2, col3 = st.columns(3)
S_bed_input = col1.number_input("Strike (° N±XX)", min_value=-90.0, max_value=90.0, value=20.0, format="%.1f", key="S_bed")
D_ang_bed = col2.number_input("Dip Angle (°)", min_value=0.0, max_value=90.0, value=30.0, format="%.1f", key="D_ang_bed")
Q_bed = col3.selectbox("Dip Quadrant (N/S)", ["N", "S"], index=1, key="Q_bed")

st.header("2. Current Cross-lamina Orientation (Structure to be corrected)")
col4, col5, col6 = st.columns(3)
S_xla_input = col4.number_input("Strike (° N±XX)", min_value=-90.0, max_value=90.0, value=-30.0, format="%.1f", key="S_xla")
D_ang_xla = col5.number_input("Dip Angle (°)", min_value=0.0, max_value=90.0, value=40.0, format="%.1f", key="D_ang_xla")
Q_xla = col6.selectbox("Dip Quadrant (N/S)", ["N", "S"], index=1, key="Q_xla")

st.divider()

if st.button("🚀 Run Correction Calculation", use_container_width=True, type="primary"):
    try:
        S_final, D_final, D_dir_final, pc_A_dir, pc_B_dir, S_pc_A, S_pc_B = perform_tilt_correction(
            S_bed_input, D_ang_bed, Q_bed, S_xla_input, D_ang_xla, Q_xla
        )
        
        st.header("✅ 3. Corrected Result (Depositional Cross-lamina Orientation)")
        st.markdown(f"**The orientation of the cross-lamina before tectonic tilting was...**")
        st.success(f"**Strike: {S_final}**")
        st.success(f"**Dip: {D_final}**")
        
        st.header("💡 Paleocurrent Direction Candidates")
        st.markdown(f"The corrected dip direction (azimuth) is $\mathbf{{ {D_dir_final:.1f}° }}$")
        st.info(f"Candidate 1: **{pc_A_dir:.1f}°** (Perpendicular to strike {S_pc_A})")
        st.info(f"Candidate 2: **{pc_B_dir:.1f}°** (Perpendicular to strike {S_pc_B})")
        st.caption("Determining the true paleocurrent direction requires field observation of foreset truncation and top/bottom indicators.")

    except ValueError as e:
        st.error(f"Input Error: {e}")
    except Exception as e:
        st.error(f"An unexpected error occurred during calculation. Please check your inputs: {e}")
