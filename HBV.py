import dataclasses
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pandas import DataFrame
import datetime as dt


@dataclass
class MeasuredData:
    date: list[dt.date]      # date (YYYY-MM-DD)
    temp: list[float]        # temperature (°C)
    precip: list[float]      # precipitation (mm/d)
    pet: list[float]         # potential evapotranspiration (mm/d)
    obs_sd: list[float]      # observed snow depth (cm)
    obs_q: list[float]       # observed runoff (mm/d)

@dataclass
class SimulatedData:
    act_precip: list[float] = field(default_factory=list)     # simulated actual precipitation (mm/d)
    interception: list[float] = field(default_factory=list)   # simulated interception (mm/d)
    evap: list[float] = field(default_factory=list)           # simulated actual evapotranspiration (mm/d)
    runoff: list[float] = field(default_factory=list)         # simulated daily runoff with delay (mm/d)
    swe: list[float] = field(default_factory=list)            # simulated snow water equivalent (mm)
    soil_moisture: list[float] = field(default_factory=list)  # simulated daily soil moisture (mm)
    upper_zone: list[float] = field(default_factory=list)     # simulated daily soil upper storage (mm)
    lower_zone: list[float] = field(default_factory=list)     # simulated daily soil lower storage (mm)
    snow_depth: list[float] = field(default_factory=list)     # simulated snow depth (cm)
    
@dataclass
class SnowParams:
    temp_min: float        # Tmin — Lower temperature limit for snow/rain (°C)
    temp_max: float        # Tmax — Upper temperature limit for snow/rain (°C)
    rain_corr: float         # cr — rainfall correction factor
    snow_corr: float         # cs — snowfall correction factor
    melt_rate: float         # kd — degree-day snowmelt factor (mm/°C/d)
    freeze_rate: float       # kf — refreezing factor (mm/°C/d)
    interception_fr: float      # interception fraction
    liq_retention: float     # lmax — Liquid water retention parameter
    snow_density: float      # snow density (g/cm3)

@dataclass
class SoilParams:
    field_capacity: float    # fc — field capacity / maximum soil moisture storage (mm)
    lp_limit: float          # lp — limit for potential evapotranspiration
    beta: float              # Beta Parameter in soil routine
    uz_limit: float          # uzl — upper zone storage limit (mm)
    percolation: float       # perc — percolation form upper zone to lower zone (mm/d)
    crop_coeff: float        # ccoeff — crop coefficient for PET
    imperviousness: float    # fraction of impervious area

@dataclass
class RoutingParams:
    k0: float                # fast recession coefficient (1/d)
    k1: float                # upper zone recession coefficient (1/d)
    k2: float                # lower zone recession coefficient (1/d)
    maxbas: int              # triangular routing width (hours)

@dataclass
class ModelState:
    sweice: float = 0.0          # snow water equivalent ice (mm)
    sweliq: float = 0.0          # snow water equivalent liquid (mm)
    soil_moisture: float = 0.0   # soil moisture box (mm)
    upper_zone: float = 0.0      # soil moisture upper zone (mm)
    lower_zone: float = 0.0      # soil moisture lower zone (mm)
    routing_delay: np.ndarray = field(default_factory=lambda: np.zeros(100))
    
@dataclass
class LandUseConfig:
    name: str                 # "agricultural", "forest", "urban"
    area_fraction: float      # catchment fraction for this land use
    snow: SnowParams
    soil: SoilParams
    routing: RoutingParams
    state: ModelState
    simulations: SimulatedData


def load_parameters(parameters: pd.DataFrame):
    '''
    Loads the initial hbv parameter values from filepath
    Saves the parameters to dataclasses

    Returns list of LandUseConfig classes for each land use type
    '''
    df = parameters
    
    # Extract columns for each land use
    agric  = df['Value_Agric'].values
    forest = df['Value_Forest'].values
    urban  = df['Value_Urban'].values
    
    land_use_columns = [
        ('agricultural', agric),
        ('forest',       forest),
        ('urban',        urban),
    ]
    
    # Land use fractions are on row 25 (index 24)
    fractions = [agric[24], forest[24], urban[24]]
    
    land_use_params = []
    for (name, p), fraction in zip(land_use_columns, fractions):
        lu = LandUseConfig(
            name=name,
            area_fraction=fraction,
            snow=SnowParams(
                temp_min    = p[0],   # Tmin °C
                temp_max    = p[1],   # Tmax °C
                rain_corr     = p[2],   # cr
                snow_corr     = p[3],   # cs
                interception_fr = p[4],   # interception fraction
                melt_rate     = p[5],   # kd mm/°C/d
                freeze_rate   = p[6],   # kf mm/°C/d
                liq_retention = p[7],   # Lmax
                snow_density  = p[22],  # bulk snow density g/cm3
            ),
            soil=SoilParams(
                field_capacity = p[8],   # FC mm
                lp_limit       = p[9],   # LP
                beta           = p[10],  # Beta
                uz_limit       = p[11],  # UZL mm
                percolation    = p[12],  # PERC mm/d
                crop_coeff     = p[17],  # crop coefficient
                imperviousness = p[23],  # imperviousness fraction
            ),
            routing=RoutingParams(
                k0     = p[13],       # K0 1/d
                k1     = p[14],       # K1 1/d
                k2     = p[15],       # K2 1/d
                maxbas = int(p[16]),  # MaxBas h
            ),
            state=ModelState(
                sweice        = p[18],  # initial SWE mm
                sweliq        = 0.0,
                soil_moisture = p[19],  # initial soil moisture mm
                upper_zone    = p[20],  # initial SUZ mm
                lower_zone    = p[21],  # initial SLZ mm
            ),
            simulations=SimulatedData(),
        )
        land_use_params.append(lu)

    return land_use_params


def load_measurements(met_data: pd.DataFrame) -> MeasuredData:
    '''
    Loads the measured values from dataframe

    Returns MeasuredData dataclass
    '''
    df = met_data

    # Extract values
    date = df.index
    precip = df['Prec_mm/d'].values
    temp = df['Tair_oC'].values
    pet = df['Epot_mm/d'].values
    obs_sd = df['MeasSnow_cm'].values
    obs_q = df['MeasRunoff_mm/d'].values

    measured = MeasuredData(
        date=date,
        temp=temp,
        precip=precip,
        pet=pet,
        obs_sd=obs_sd,
        obs_q=obs_q
    )

    return measured
    

# Function to calculate the ordinates (y-values) for the runoff delay
def calculate_ordinates(maxbas: int) -> np.ndarray:
    """
    Calculates the triangular delay function ordinates for runoff delay
    Input is maxbas in hpurs
    Output np.ndarray with the weights
    """
    if maxbas < 1:
        raise ValueError(f"maxbas must be >= 1, got {maxbas}")

    # restrict the delay to be maximum of 99
    maxbas = min(int(maxbas), 99)

    midpoint = maxbas / 2            # Calculate the mid highest point
    i = np.arange(1, maxbas + 1)     # Array of maxbas hours from 0 to maxbas [1, 2, ..., maxbas]
    
    # Peak height - distance from center * slope
    weights = 2/maxbas - abs(i - midpoint) * 4 / maxbas**2
    weights = np.maximum(weights, 0)       # clip out negative values
    weights /= weights.sum()               # normalise to sum = 1

    return weights


def snow_hourly_routine(
    temp: float,   # °C
    precip: float, # mm/d
    state: ModelState,
    snow: SnowParams,
    dt: float,
):
    '''
    Snow routine for hourly timestep

    Inputs:
    - temperature of the day (C)
    - precipitation (mm/d)
    - model state variables
    - snow parameters
    - daily timestep

    Returns updated model state, outflow from snowpack, interception and the total corrected precipitation
    '''
    # Calculate the fraction of rainfall (fr) and snowfall (fs)
    rain_fraction = np.clip(
        (temp - snow.temp_min) / (snow.temp_max - snow.temp_min),
        0.0, 1.0
    )
    snow_fraction = 1 - rain_fraction

    # Corrected gauged rain (Pr) and snow (Ps)
    precip_rain = precip * rain_fraction * snow.rain_corr   # corrected rainfall before interception (mm/d)
    precip_snow = precip * snow_fraction * snow.snow_corr   # corrected snowfall before interception (mm/d)
    total_precip = precip_rain + precip_snow                # total precipitation rate (mm/d)
    
    # Remove interception from rains
    efficient = 1 - snow.interception_fr                       # fraction of efficient precipitation to ground
    precip_rain = precip_rain * efficient                   # efficient rain to ground
    precip_snow = precip_snow * efficient                   # efficient snow to ground
    interception = total_precip * snow.interception_fr         # intercepted snow and rain to canopy

    # Melting and refreezing in the snowpack in the beginning of the time step
    # Snow melting (happens only above Tmin)
    melt = min(state.sweice/dt, max(snow.melt_rate * (temp - snow.temp_min), 0.0)) # (mm/d)

    # Water refreezing in snowpack (happens only below Tmin so there is no rainfall or melt available)
    freeze = min(state.sweliq/dt, max(snow.freeze_rate * (snow.temp_min - temp), 0.0)) # (mm/d)
    
    # Update ice in the snowpack
    state.sweice = max(state.sweice + (precip_snow + freeze - melt) * dt, 0.0)

    # Calculate potential liquid storage
    liquid_capacity = snow.liq_retention * state.sweice # mm
    potential_sweliq = state.sweliq + (precip_rain + melt - freeze) * dt # mm

    # Drain excess liquid as outflow
    excess_liquid = max(potential_sweliq - liquid_capacity, 0.0)
    rainmelt = excess_liquid / dt # (mm/d)

    # Update liquid storage
    state.sweliq = min(potential_sweliq, liquid_capacity)

    return state, rainmelt, interception, total_precip

def soil_hourly_routine(
    pet: float,  # mm/d
    rainmelt: float, # mm/d
    state: ModelState,
    soil: SoilParams,
    routing: RoutingParams,
    dt: float,
):
    # 1. Quick runoff from impervious surfaces
    quickrunoff = rainmelt * soil.imperviousness         # (mm/d)
    pervious = 1 - soil.imperviousness
    
    # 2. Evapotranspiration
    pet_pervious = pet * pervious * soil.crop_coeff
    eact = pet_pervious * min((state.soil_moisture / (soil.field_capacity * soil.lp_limit)), 1.0) # (mm/d)
    if state.sweice > 0.0:
        eact = 0.0

    # 3. Infiltration
    infiltration = rainmelt - quickrunoff           # (mm/d)
    
    # 4. Recharge 
    recharge = infiltration * (state.soil_moisture / soil.field_capacity)**soil.beta      # (mm/d)
    
    # 5. Update soil moisture box
    # can range from 0 to field capacity
    state.soil_moisture = state.soil_moisture + (infiltration - eact - recharge) * dt  # (mm)
    state.soil_moisture = np.clip(state.soil_moisture, 0.0, soil.field_capacity)
    
    # 6. Fast runoff from upper zone
    # This describes excess above upper zone threshold
    q0 = max(routing.k0 * (state.upper_zone - soil.uz_limit), 0.0)  # (1/d * (mm - mm) = mm/d)
    
    # 7. Slow runoff from upper zone
    q1 = routing.k1 * state.upper_zone                               # (1/d * mm = mm/d)
    
    # 8. Percolation
    available = state.upper_zone / dt + recharge - q0 - q1           # (mm/d)
    perc = min(max(available, 0.0), soil.percolation)           # (mm/d)
    
    # 9. Update upper zone
    state.upper_zone = max(state.upper_zone + (recharge - perc - q0 - q1)*dt, 0.0)   # (mm)
    
    # 10. Baseflow from lower zone
    q2 = routing.k2 * state.lower_zone                               # (mm/d)
    
    # 11. Update lower zone
    state.lower_zone = max(state.lower_zone + (perc - q2)*dt, 0.0)   # (mm)
    
    # 12. Compute total runoff
    q = q0 + q1 + q2 + quickrunoff
    
    return q, eact   # (mm/d), (mm/d)


def hbv_all( 
    measured: MeasuredData, 
    land_uses: list[LandUseConfig], 
) -> list[float]:
    
    days = len(measured.date)
    hours = 24
    dt = 1/hours # Daily timestep
    for lu in land_uses: # Loop through HBV:s for different land uses
        
        # Calculate the delay function weights
        weights = calculate_ordinates(lu.routing.maxbas)
        
        # Daily loop
        for day in range(days):
            temp = measured.temp[day]                     # Daily emperature (°C)
            precip = measured.precip[day]                 # Daily precipitation (mm/d)
            pet = measured.pet[day]                       # Daily potential evapotranspiration PET (mm/d)
            
            sumqdel = 0.0                                 # Daily delayed runoff
            sum_interception = 0.0                        # Daily accumulated interception
            sum_evap = 0.0                                # Daily accumulated actual ET
            sum_precip = 0.0
            # Hourly loop
            for hour in range(hours):
                # Update snow state and calculate snow melt and rain (rainmelt)
                # Returns land use state object, rainmelt (mm/d), and interception (mm/d)
                lu.state, rainmelt, interception, total_precip = snow_hourly_routine(temp, precip, lu.state, lu.snow, dt)
                # Runoff rate from surface and soil storages
                q, eact = soil_hourly_routine(pet, rainmelt, lu.state, lu.soil, lu.routing, dt)

                sum_interception += interception
                sum_evap += eact
                sum_precip += total_precip

                # Update the delayed runoff
                # Add weighted runoff into the delay buffer
                n = len(weights)
                lu.state.routing_delay[:n] += weights * q
                # Read the current output
                delayed_q = lu.state.routing_delay[0]
                sumqdel += delayed_q
            
                # Shift the buffer forward one step
                lu.state.routing_delay[:-1] = lu.state.routing_delay[1:]
                lu.state.routing_delay[-1]  = 0.0
            
            # Add daily values to simulated data
            lu.simulations.soil_moisture.append(lu.state.soil_moisture) # (mm)
            lu.simulations.upper_zone.append(lu.state.upper_zone) # (mm)
            lu.simulations.lower_zone.append(lu.state.lower_zone)  # (mm)
            lu.simulations.runoff.append(sumqdel/hours)  # (mm/d)
            lu.simulations.interception.append(sum_interception/hours)  # (mm/d)
            lu.simulations.evap.append(sum_evap/hours)  # (mm/d)
            lu.simulations.swe.append(lu.state.sweice + lu.state.sweliq)  # (mm)
            lu.simulations.act_precip.append(sum_precip/hours) # (mm/d)
            # Snow depth  snow_depth = SWE / snow_density
            snow_depth = (lu.state.sweice + lu.state.sweliq) / (10 * lu.snow.snow_density) # (mm + mm) / (10 * (g/cm3))
            lu.simulations.snow_depth.append(snow_depth)
            
        # Daily loop ends
    # Land use loop ends
    # Area-weighted catchment runoff
    total_runoff = np.zeros(days)
    for lu in land_uses:
        total_runoff += lu.area_fraction * np.array(lu.simulations.runoff)
    return total_runoff, land_uses

