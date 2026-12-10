import ee
import geemap

ee.Initialize(project="sincere-lexicon-514214-e7")

# Belagavi location
point = ee.Geometry.Point([74.5, 15.85])

# Fetch Sentinel-2 imagery
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(point)
    .filterDate("2025-01-01", "2025-02-01")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    .sort("CLOUDY_PIXEL_PERCENTAGE")
)

image = collection.first()

print("Satellite image fetched successfully!")
print("Image date:", image.date().format("YYYY-MM-dd").getInfo())

# Display satellite map
Map = geemap.Map(basemap="SATELLITE")
Map.centerObject(point, 10)
Map.addLayer(
    image,
    {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000},
    "Sentinel-2 Image"
)

Map.to_html("satellite_map.html")
print("Map saved as satellite_map.html")