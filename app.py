import streamlit as st
import ee
import geemap
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="GeoClimate AI", page_icon="🌍", layout="wide")

EE_PROJECT = "sincere-lexicon-514214-e7"
FIRST_YEAR = 2005
LAST_YEAR = 2025

MODULES = {
    "Rainfall Monitoring": "Rainfall",
    "Temperature Analysis": "Temperature",
    "Vegetation Analysis": "Vegetation",
    "Deforestation Detection": "Deforestation",
    "Integrated Analysis": "Integrated Analysis",
}


@st.cache_resource
def initialize_ee():
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)
    return True


@st.cache_resource
def get_boundaries():
    india_fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(
        ee.Filter.eq("ADM0_NAME", "India")
    )
    states_fc = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.eq("ADM0_NAME", "India")
    )
    districts_fc = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(
        ee.Filter.eq("ADM0_NAME", "India")
    )
    return india_fc, states_fc, districts_fc


def get_names(fc, property_name):
    return sorted(fc.aggregate_array(property_name).distinct().getInfo())


def get_region(level, state_name, district_name, india_fc, states_fc, districts_fc):
    if level == "India":
        return india_fc.geometry(), india_fc
    if level == "State":
        fc = states_fc.filter(ee.Filter.eq("ADM1_NAME", state_name))
    else:
        fc = districts_fc.filter(
            ee.Filter.And(
                ee.Filter.eq("ADM1_NAME", state_name),
                ee.Filter.eq("ADM2_NAME", district_name),
            )
        )
    if fc.size().getInfo() == 0:
        raise ValueError("The selected boundary could not be found in GAUL.")
    return fc.geometry(), fc


def annual_ndvi(year, region):
    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")
    collection = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterBounds(region)
        .filterDate(start, end)
        .select(["NDVI", "SummaryQA"])
        .map(
            lambda image: image.updateMask(image.select("SummaryQA").lte(1))
            .select("NDVI").multiply(0.0001).rename("NDVI")
        )
    )
    return collection.mean().rename("NDVI")


def annual_rainfall(year, region):
    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")
    return (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(region).filterDate(start, end)
        .select("precipitation").sum().rename("Rainfall")
    )


def annual_temperature(year, region):
    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")
    return (
        ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
        .filterBounds(region).filterDate(start, end)
        .select("temperature_2m").mean()
        .subtract(273.15).rename("Temperature_C")
    )


def landsat_mask(image):
    qa = image.select("QA_PIXEL")
    mask = (
        qa.bitwiseAnd(1 << 3).eq(0)
        .And(qa.bitwiseAnd(1 << 4).eq(0))
        .And(qa.bitwiseAnd(1 << 1).eq(0))
    )
    return image.updateMask(mask)


def landsat_ndvi(image, sensor):
    image = landsat_mask(image)
    if sensor in ("L5", "L7"):
        red, nir = "SR_B3", "SR_B4"
    else:
        red, nir = "SR_B4", "SR_B5"
    scaled = image.select([red, nir]).multiply(0.0000275).add(-0.2)
    return scaled.normalizedDifference([nir, red]).rename("NDVI").copyProperties(
        image, ["system:time_start"]
    )


def annual_landsat_ndvi(year, region):
    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")
    specs = [
        ("LANDSAT/LT05/C02/T1_L2", "L5"),
        ("LANDSAT/LE07/C02/T1_L2", "L7"),
        ("LANDSAT/LC08/C02/T1_L2", "L8"),
        ("LANDSAT/LC09/C02/T1_L2", "L9"),
    ]
    merged = None
    for collection_id, sensor in specs:
        def process_image(image, selected_sensor=sensor):
            return landsat_ndvi(image, selected_sensor)
        collection = (
            ee.ImageCollection(collection_id)
            .filterBounds(region).filterDate(start, end)
            .map(process_image)
        )
        merged = collection if merged is None else merged.merge(collection)
    return merged.mean().rename("NDVI")


def regional_mean(image, region, scale):
    result = image.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=region, scale=scale,
        maxPixels=1e10, bestEffort=True
    )
    value = result.values().get(0)
    return ee.Number(value).getInfo()


def regional_sum_area_km2(mask_image, region, scale=1000):
    area = ee.Image.pixelArea().updateMask(mask_image).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=region, scale=scale,
        maxPixels=1e10, bestEffort=True
    ).values().get(0)
    return ee.Number(area).divide(1e6).getInfo()


def build_map(region_fc, layers):
    map_view = geemap.Map()
    map_view.add_basemap("SATELLITE")
    map_view.centerObject(region_fc, 5)
    map_view.addLayer(
        region_fc.style(color="red", fillColor="00000000", width=2),
        {}, "Selected boundary"
    )
    for image, vis, name in layers:
        map_view.addLayer(image, vis, name)
    map_view.addLayerControl()
    return map_view


def make_year_series(module, region, first_year, last_year):
    rows = []
    for year in range(first_year, last_year + 1):
        if module == "Rainfall":
            image, scale, band = annual_rainfall(year, region), 5566, "Rainfall"
        elif module == "Temperature":
            image, scale, band = annual_temperature(year, region), 11132, "Temperature_C"
        elif module == "Vegetation":
            image, scale, band = annual_ndvi(year, region), 1000, "NDVI"
        else:
            image, scale, band = annual_landsat_ndvi(year, region), 1000, "NDVI"
        rows.append({
            "Year": year,
            "Value": regional_mean(image.select(band), region, scale)
        })
    return pd.DataFrame(rows)


def analyze_standard(module, region, region_fc, start_year, end_year):
    if module == "Rainfall":
        start_img, end_img = annual_rainfall(start_year, region), annual_rainfall(end_year, region)
        scale, unit = 5566, "mm"
        vis = {"min": 0, "max": 3000, "palette": ["white", "lightblue", "blue", "darkblue"]}
        label, chart_module = "Annual rainfall", "Rainfall"
    elif module == "Temperature":
        start_img, end_img = annual_temperature(start_year, region), annual_temperature(end_year, region)
        scale, unit = 11132, "°C"
        vis = {"min": 10, "max": 35, "palette": ["blue", "cyan", "yellow", "orange", "red"]}
        label, chart_module = "Annual mean temperature", "Temperature"
    elif module == "Vegetation":
        start_img, end_img = annual_ndvi(start_year, region), annual_ndvi(end_year, region)
        scale, unit = 1000, "NDVI"
        vis = {"min": 0, "max": 0.8, "palette": ["brown", "yellow", "green", "darkgreen"]}
        label, chart_module = "Annual mean NDVI", "Vegetation"
    else:
        start_img, end_img = annual_landsat_ndvi(start_year, region), annual_landsat_ndvi(end_year, region)
        scale, unit = 1000, "NDVI"
        vis = {"min": 0, "max": 0.8, "palette": ["brown", "yellow", "green", "darkgreen"]}
        label, chart_module = "Annual mean Landsat NDVI", "Deforestation"

    start_value = regional_mean(start_img, region, scale)
    end_value = regional_mean(end_img, region, scale)
    if start_value is None or end_value is None:
        st.warning("No valid dataset values were returned for this selection.")
        return

    change = end_value - start_value
    pct = change / start_value * 100 if start_value != 0 else None
    st.subheader(f"{module} analysis")
    c1, c2, c3 = st.columns(3)
    fmt = (lambda x: f"{x:.4f}") if unit == "NDVI" else (lambda x: f"{x:.2f} {unit}")
    c1.metric(f"{start_year} {label}", fmt(start_value))
    c2.metric(f"{end_year} {label}", fmt(end_value))
    c3.metric(
        "Change",
        f"{change:+.4f}" if unit == "NDVI" else f"{change:+.2f} {unit}",
        f"{pct:+.2f}%" if pct is not None else None
    )

    if change > 0.01:
        st.info(f"{module}: an increase was observed between {start_year} and {end_year}.")
    elif change < -0.01:
        st.info(f"{module}: a decrease was observed between {start_year} and {end_year}.")
    else:
        st.info(f"{module}: little overall change was observed between {start_year} and {end_year}.")

    layers = [(start_img, vis, str(start_year)), (end_img, vis, str(end_year))]
    if module == "Deforestation":
        tree_cover = ee.Image("ESA/WorldCover/v100/2020").select("Map").eq(10)
        loss_mask = end_img.subtract(start_img).lte(-0.20).And(tree_cover)
        loss_area = regional_sum_area_km2(loss_mask, region, 1000)
        tree_area = regional_sum_area_km2(tree_cover, region, 30)
        loss_pct = loss_area / tree_area * 100 if tree_area else 0
        st.write(f"Potential forest-loss area: **{loss_area:,.2f} km²**")
        st.write(f"Potential loss as a share of mapped tree-cover area: **{loss_pct:.2f}%**")
        st.caption(
            "Landsat NDVI decline threshold (≤ -0.20) within ESA WorldCover tree cover. "
            "This is a potential-loss indicator, not confirmation of deforestation."
        )
        layers.append((loss_mask.selfMask(), {"palette": ["red"]}, "Potential forest loss"))
    else:
        st.caption("Change is calculated from regional mean values using the selected dataset.")

    df = make_year_series(chart_module, region, start_year, end_year)
    fig = px.line(df, x="Year", y="Value", markers=True, title=f"{module}: year-wise trend")
    st.plotly_chart(fig, use_container_width=True)
    build_map(region_fc, layers).to_streamlit(height=520)


def integrated_analysis(region, region_fc, start_year, end_year):
    st.subheader("Integrated GeoClimate AI analysis")
    st.write("Combining rainfall, temperature, vegetation and potential forest-loss indicators.")

    rain0 = regional_mean(annual_rainfall(start_year, region), region, 5566)
    rain1 = regional_mean(annual_rainfall(end_year, region), region, 5566)
    temp0 = regional_mean(annual_temperature(start_year, region), region, 11132)
    temp1 = regional_mean(annual_temperature(end_year, region), region, 11132)
    veg0 = regional_mean(annual_ndvi(start_year, region), region, 1000)
    veg1 = regional_mean(annual_ndvi(end_year, region), region, 1000)

    forest0 = annual_landsat_ndvi(start_year, region)
    forest1 = annual_landsat_ndvi(end_year, region)
    tree_cover = ee.Image("ESA/WorldCover/v100/2020").select("Map").eq(10)
    loss_mask = forest1.subtract(forest0).lte(-0.20).And(tree_cover)
    loss_area = regional_sum_area_km2(loss_mask, region, 1000)
    tree_area = regional_sum_area_km2(tree_cover, region, 30)
    loss_pct = loss_area / tree_area * 100 if tree_area else 0

    results = pd.DataFrame(
        [
            ["Rainfall", rain0, rain1, rain1 - rain0, "mm"],
            ["Temperature", temp0, temp1, temp1 - temp0, "°C"],
            ["Vegetation NDVI", veg0, veg1, veg1 - veg0, "NDVI"],
        ],
        columns=["Indicator", str(start_year), str(end_year), "Change", "Unit"]
    )
    st.dataframe(results, use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    a.metric("Potential forest-loss area", f"{loss_area:,.2f} km²")
    b.metric("Potential loss / tree-cover area", f"{loss_pct:.2f}%")

    map_layers = [
        (annual_rainfall(end_year, region), {"min": 0, "max": 3000, "palette": ["white", "lightblue", "blue", "darkblue"]}, f"Rainfall {end_year}"),
        (annual_temperature(end_year, region), {"min": 10, "max": 35, "palette": ["blue", "cyan", "yellow", "orange", "red"]}, f"Temperature {end_year}"),
        (annual_ndvi(end_year, region), {"min": 0, "max": 0.8, "palette": ["brown", "yellow", "green", "darkgreen"]}, f"Vegetation NDVI {end_year}"),
        (loss_mask.selfMask(), {"palette": ["red"]}, "Potential forest loss"),
    ]
    st.caption(
        "Integrated summary uses regional means for rainfall, temperature and vegetation, "
        "plus a Landsat NDVI decline mask intersected with ESA WorldCover tree cover."
    )
    build_map(region_fc, map_layers).to_streamlit(height=520)


def main():
    st.title("🌍 GEOCLIMATE AI")
    st.caption("Environmental Change Analysis System")

    # Initialize Earth Engine before requesting any Earth Engine data.
    try:
        initialize_ee()
        india_fc, states_fc, districts_fc = get_boundaries()
    except Exception as exc:
        st.error("Google Earth Engine initialization or boundary loading failed.")
        st.exception(exc)
        st.stop()

    descriptions = {
        "Rainfall": "Monitors annual rainfall using CHIRPS daily precipitation data and identifies regional trends.",
        "Temperature": "Analyzes annual temperature using ERA5-Land data and identifies temperature variations.",
        "Vegetation": "Monitors vegetation health using MODIS NDVI and measures changes in green cover.",
        "Deforestation": "Uses Landsat NDVI change and ESA WorldCover tree cover to identify potential vegetation loss.",
        "Integrated Analysis": "Combines rainfall, temperature, vegetation and potential forest-loss indicators.",
    }

    if "current_page" not in st.session_state:
        st.session_state.current_page = "Dashboard"
    if "analysis_settings" not in st.session_state:
        st.session_state.analysis_settings = None

    with st.sidebar:
        st.title("🌿 GeoClimate AI")
        if st.button("🏠 Dashboard", use_container_width=True):
            st.session_state.current_page = "Dashboard"
            st.rerun()
        if st.button("📊 GeoClimate AI", use_container_width=True):
            st.session_state.current_page = "Analysis"
            st.rerun()
        st.divider()
        st.caption("Greener Planet... Brighter Future 🌱")

    if st.session_state.current_page == "Dashboard":
        st.title("Environmental Monitoring Dashboard")
        st.write("Choose a module, region and analysis period.")

        module_label = st.selectbox("Select Analysis Module", list(MODULES.keys()))
        region_level = st.selectbox("Select Region Level", ["India", "State", "District"])

        state_name = None
        district_name = None
        if region_level in ("State", "District"):
            state_names = get_names(states_fc, "ADM1_NAME")
            state_name = st.selectbox("Select State", state_names)

        if region_level == "District":
            district_fc = districts_fc.filter(ee.Filter.eq("ADM1_NAME", state_name))
            district_names = get_names(district_fc, "ADM2_NAME")
            district_name = st.selectbox("Select District", district_names)

        years = list(range(FIRST_YEAR, LAST_YEAR + 1))
        start_year = st.selectbox("Start Year", years, index=15)
        end_year = st.selectbox("End Year", years, index=20)

        if st.button("Analyze", type="primary", use_container_width=True):
            if start_year > end_year:
                st.error("Start year must be before or equal to end year.")
            else:
                st.session_state.analysis_settings = {
                    "module": MODULES[module_label],
                    "module_label": module_label,
                    "region_level": region_level,
                    "state": state_name,
                    "district": district_name,
                    "start_year": start_year,
                    "end_year": end_year,
                }
                st.session_state.current_page = "Analysis"
                st.rerun()

    elif st.session_state.current_page == "Analysis":
        st.title("GeoClimate AI – Analysis")

        if st.button("← Back to Dashboard"):
            st.session_state.current_page = "Dashboard"
            st.rerun()

        settings = st.session_state.analysis_settings
        if settings is None:
            st.warning("Please select your analysis options on the Dashboard.")
            if st.button("Go to Dashboard"):
                st.session_state.current_page = "Dashboard"
                st.rerun()
            return

        module = settings["module"]
        region_level = settings["region_level"]
        state_name = settings["state"]
        district_name = settings["district"]
        start_year = settings["start_year"]
        end_year = settings["end_year"]

        st.subheader(settings["module_label"])
        st.write(descriptions[module])
        st.write(f"Analysis period: **{start_year}–{end_year}**")

        try:
            region, region_fc = get_region(
                region_level, state_name, district_name,
                india_fc, states_fc, districts_fc
            )
            if module == "Integrated Analysis":
                integrated_analysis(region, region_fc, start_year, end_year)
            else:
                analyze_standard(module, region, region_fc, start_year, end_year)
        except Exception as exc:
            st.error("Analysis could not be completed.")
            st.exception(exc)



if __name__ == "__main__":
    main()

def show_satellite_image(region_fc, start_date, end_date):
    try:
        # Get Landsat 8 satellite collection
        landsat = ee.ImageCollection(
            "LANDSAT/LC08/C02/T1_L2"
        )

        # Filter images by selected region and dates
        landsat = landsat.filterBounds(region_fc)
        landsat = landsat.filterDate(start_date, end_date)
        landsat = landsat.filter(
            ee.Filter.lt("CLOUD_COVER", 20)
        )

        # Check whether images are available
        image_count = landsat.size().getInfo()

        if image_count == 0:
            st.warning(
                "No Landsat images found for this region and date range. "
                "Try another date range."
            )
            return

        # Create median satellite image
        image = landsat.median().clip(region_fc)

        # True-color visualization
        visualization = {
            "bands": ["SR_B4", "SR_B3", "SR_B2"],
            "min": 7000,
            "max": 18000,
            "gamma": 1.3
        }

        # Display satellite image in Streamlit
        st.subheader("Landsat 8 Satellite Imagery")

        m = geemap.Map()
        m.centerObject(region_fc, 10)

        m.addLayer(
            image,
            visualization,
            "Landsat 8 True Color"
        )

        m.addLayer(
            region_fc,
            {"color": "yellow"},
            "Selected District Boundary"
        )

        m.addLayerControl()
        m.to_streamlit(height=550)

    except Exception as e:
        st.error(f"Satellite image error: {e}")