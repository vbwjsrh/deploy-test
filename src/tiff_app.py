"""
This file version is the complete code that directly saves and loads GeoTIFF files.
"""
import streamlit as st
from streamlit_folium import st_folium
import folium
from folium.plugins import Draw
import numpy as np
import pandas as pd
import joblib
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as cx
from shapely.geometry import Point, box
import rioxarray as rxr
from pyproj import Proj, Transformer
from scipy.spatial import cKDTree
from tqdm import tqdm

# Model Saving
import joblib

# Feature Engineering
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Supress Warnings
import warnings
warnings.filterwarnings('ignore')

# Import Data Science Packages
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Import common GIS tools
import xarray as xr
import matplotlib.pyplot as plt
import rioxarray as rio
import rasterio
from matplotlib.cm import RdYlGn,jet,RdBu

# Geospatial raster data handling
import rioxarray as rxr

# Coordinate transformations
from pyproj import Proj, Transformer, CRS

# Others
import os
from tqdm import tqdm

# ckdTree for mapping
from scipy.spatial import cKDTree

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

# Import Planetary Computer tools
import stackstac
import pystac_client
import planetary_computer
from odc.stac import stac_load


# set the number of columns we see
pd.set_option('display.max_columns',None)


import warnings
warnings.filterwarnings('ignore')


st.set_page_config(page_title="UHI Intensity Predictor", layout="wide")
st.title("Urban Heat Island (UHI) Intensity Predictor")
st.write("Draw a rectangle on the map to select an area and generate UHI predictions")



# Create initial map centered on default location
m = folium.Map(location=[37.77, -122.43], zoom_start=11)

# Add drawing plugin with only rectangle enabled
draw = Draw(
    export=True, 
    draw_options={
        'rectangle': True, 
        'polyline': False, 
        'polygon': False, 
        'circle': False, 
        'marker': False
    }
)
draw.add_to(m)

# Display folium map in Streamlit
map_data = st_folium(m, width=700, height=500)



if map_data and map_data.get("last_active_drawing"):
    rect_coords = map_data["last_active_drawing"]["geometry"]["coordinates"][0]
    lats = [coord[1] for coord in rect_coords]
    lons = [coord[0] for coord in rect_coords]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)
    
    st.write("### Bounding Box Coordinates:")
    st.write(f"Min Latitude: {min_lat}")
    st.write(f"Max Latitude: {max_lat}")
    st.write(f"Min Longitude: {min_lon}")
    st.write(f"Max Longitude: {max_lon}")
    
    greensburg_location = (min_lon, min_lat, max_lon, max_lat)


#! Satellite Imagery Creation Functions
# create a function that can collect satellite data
def create_xarray_data(location, date_range, satellite, cloud_coverage, bands, resolution):
    """
    Fetch Sentinel-2 imagery as an xarray dataset.

    Parameters:
    - location: Tuple (min_lon, min_lat, max_lon, max_lat) defining the bounding box.
    - date_range: String in 'YYYY-MM-DD/YYYY-MM-DD' format defining the time window.
    - satellite: Name of the satellite collection (e.g., 'sentinel-2-l2a').
    - cloud_coverage: Max cloud cover percentage (integer, e.g., 30 for <30% clouds).
    - bands: List of band names (e.g., ['B02', 'B03', 'B04'] for RGB).
    - resolution: Desired spatial resolution in meters (e.g., 10m for Sentinel-2).

    Returns:
    - xarray.Dataset containing the requested satellite data.
    """

    # Define bounding box
    # Connect to Microsoft Planetary Computer STAC API
    stac = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")


    # Search for matching satellite imagery
    search = stac.search(
        bbox=location,
        datetime=date_range,
        collections=[satellite],
        query={"eo:cloud_cover": {"lt": cloud_coverage}},
    )

    # Convert search results to a list
    items = list(search.get_items())
    print(f'Satellite Images Found: {len(items)}')

    if not items:
        raise ValueError("No STAC items found for the given parameters.")

    # Sign the items for access
    signed_items = [planetary_computer.sign(item) for item in items]

    # Load data using stackstac
    data = stac_load(
        signed_items,
        bands=bands,
        crs="EPSG:4326",  # Latitude-Longitude
        resolution=resolution / 111320.0,  # Ensure resolution is in meters
        chunks={"x": 2048, "y": 2048},  # Optimize chunking
        dtype="uint16",
        patch_url=planetary_computer.sign,
        bbox=location
    )

    return data


def sentinel_1_xarray(location,date_range,satellite,bands):
    # Step 1: Connect to the Planetary Computer STAC API
    catalog_url = "https://planetarycomputer.microsoft.com/api/stac/v1"
    catalog = pystac_client.Client.open(catalog_url)

    search = catalog.search(
        collections=[satellite],  # Sentinel-1 GRD product
        bbox=location,
        datetime=date_range,
        limit=10
    )

    # Step 3: Retrieve the items
    items = list(search.items())
    print(f"Found {len(items)} Sentinel-1 scenes.")

    signed_items = [planetary_computer.sign(item).to_dict() for item in items]

        # Define the pixel resolution for the final product
    # Define the scale according to our selected crs, so we will use degrees
    resolution = 10  # meters per pixel
    scale = resolution / 111320.0 # degrees per pixel for crs=4326

    # 'items' is a list of STAC Items from a prior search (e.g., via pystac_client)
    sentinel_1_july_26th = stac_load(
        items,                           # STAC Items from Sentinel-1 GRD search
        bands=bands,             # Sentinel-1 polarization bands
        crs="EPSG:4326",                # Latitude-Longitude coordinate system
        resolution=scale,               # Degrees (set 'scale' to desired resolution, e.g., 0.0001 for ~10 m)
        chunks={"x": 2048, "y": 2048},  # Dask chunks for lazy loading
        dtype="uint16",                 # GRD data typically uint16 (check metadata if float32 needed)
        patch_url=planetary_computer.sign,  # Sign URLs for Planetary Computer access
        bbox=location                     # Bounding box in EPSG:4326 [min_lon, min_lat, max_lon, max_lat]
    )

    return sentinel_1_july_26th

import os

def output_file(filename, image_data, bounds, bands, location):
    """
    Saves a multi-band raster (GeoTIFF) from an xarray dataset.

    Parameters:
    - filename (str): Name of the output file (e.g., "output.tif").
    - image_data (xarray.DataArray or xarray.Dataset): The dataset containing band data.
    - bounds (tuple): Bounding box (min_lon, min_lat, max_lon, max_lat).
    - bands (list): List of band names to include in the output file.

    Returns:
    - None (Saves the GeoTIFF file)
    """

    filename = os.path.join(location, filename)

    # Extract width and height from dataset dimensions
    height = image_data.dims["latitude"]
    width = image_data.dims["longitude"]

    # Create raster transform using bounding box
    gt = rasterio.transform.from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], width, height)

    # Assign CRS and transform to the dataset
    image_data.rio.write_crs("epsg:4326", inplace=True)
    image_data.rio.write_transform(transform=gt, inplace=True)

    # Create GeoTIFF output file
    with rasterio.open(filename, 'w', driver='GTiff', width=width, height=height,
                       crs='epsg:4326', transform=gt, count=len(bands),
                       compress='lzw', dtype='float64') as dst:
        for i, band in enumerate(bands):
            dst.write(image_data[band].values, i + 1)  # Ensure NumPy array format

    print(f"GeoTIFF saved: {filename}")
    
    
# function to create a median mosaic
def median_mosaic(data):
    median = data.median(dim='time').compute()
    return median

def create_lidar_data(satellite,location,date_range):
    client = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1/",
    )

    search = client.search(
        collections=[satellite],
        bbox=location,
        datetime=date_range
    )

    # Retrieve items
    items = {x.collection_id: x for x in search.get_all_items()}

    # Print available collection IDs for debugging
    print("Available collection IDs:", items.keys())

    item = items[satellite]

    asset_key = 'data'

    signed_url = planetary_computer.sign(item.assets[asset_key].href)

    file = rxr.open_rasterio(signed_url)

    return file

from rasterio.transform import from_bounds

def lidar_file(filename, image_data, bounds, location):
    """
    Saves a single-band raster (GeoTIFF) from an xarray dataset.

    Parameters:
    - filename (str): Name of the output file (e.g., "output.tif").
    - image_data (xarray.DataArray): The dataset containing raster data.
    - bounds (tuple): Bounding box (min_lon, min_lat, max_lon, max_lat).
    - location (str): Directory where the file will be saved.

    Returns:
    - None (Saves the GeoTIFF file)
    """

    filename = os.path.join(location, filename)

    # Extract width and height from dataset dimensions
    time, height, width = image_data.shape  # (4097, 4097)

    # Create raster transform using bounding box
    transform = from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], width, height)

    # Assign CRS and transform to the dataset
    image_data.rio.write_crs("epsg:4326", inplace=True)
    image_data.rio.write_transform(transform, inplace=True)

    # Save the dataset as a GeoTIFF
    with rasterio.open(filename, 'w', driver='GTiff', width=width, height=height,
                       count=1, crs='epsg:4326', transform=transform, dtype='float32',
                       compress='lzw') as dst:
        dst.write(image_data.values.squeeze(), 1)  # Write the single band

    print(f"GeoTIFF saved: {filename}")



#! Helper functions
def map_satellite_data(tiff_path, training_data, band_names):
    """Extract satellite band values for given coordinates"""
    data = rxr.open_rasterio(tiff_path)
    tiff_crs = data.rio.crs
    
    latitudes = training_data['Latitude'].values
    longitudes = training_data['Longitude'].values
    
    proj_wgs84 = Proj(init='epsg:4326')
    proj_tiff = Proj(tiff_crs)
    transformer = Transformer.from_proj(proj_wgs84, proj_tiff)
    
    transformed_coords = [transformer.transform(lat, lon) for lat, lon in zip(latitudes, longitudes)]
    xs, ys = zip(*transformed_coords)
    
    band_data = {band_name: [] for band_name in band_names}
    
    for x, y in tqdm(zip(xs, ys), total=len(xs), desc="Extracting band values"):
        for band, band_name in zip(data.coords["band"].values, band_names):
            value = data.sel(x=x, y=y, band=band, method="nearest").values
            band_data[band_name].append(value)
    
    return pd.DataFrame(band_data)

def create_rounded_data(data):
    """Round coordinates and aggregate by location"""
    data = data.astype(float)
    data[['Longitude','Latitude']] = data[['Longitude','Latitude']].round(3)
    data = data.groupby(['Longitude','Latitude']).median().reset_index()
    return data

def add_nearest_data(uhi_data, data_to_map):
    """Add nearest neighbor data using KDTree"""
    elevation_coords = np.array(list(zip(data_to_map["Latitude"], data_to_map["Longitude"])))
    uhi_coords = np.array(list(zip(uhi_data["Latitude"], uhi_data["Longitude"])))
    
    tree = cKDTree(elevation_coords)
    distances, indices = tree.query(uhi_coords)
    
    uhi_data = uhi_data.copy()
    for col in data_to_map.drop(columns=['Longitude','Latitude']):
        uhi_data[col] = data_to_map.iloc[indices][col].values
    
    return uhi_data

# Combine two datasets vertically (along columns) using pandas concat function.
def combine_two_datasets(dataset1,dataset2):
    '''
    Returns a  vertically concatenated dataset.
    Attributes:
    dataset1 - Dataset 1 to be combined
    dataset2 - Dataset 2 to be combined
    '''

    data = pd.concat([dataset1,dataset2], axis=1)
    return data





if map_data and map_data.get("last_active_drawing"):
    with st.spinner("Creating prediction grid..."):
        # Create grid with 270x280 points
        long = np.linspace(min_lon, max_lon, 270)
        lat = np.linspace(min_lat, max_lat, 280)
        longitudes, latitudes = np.meshgrid(long, lat)
        
        location_df = pd.DataFrame({
            'Longitude': longitudes.flatten(),
            'Latitude': latitudes.flatten()
        })
        
        st.success(f"Created grid with {len(location_df)} points")






    # Define band names
    sentinel_2_bands = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    sentinel_1_bands = ['vv','vh']
    thermal_bands = ['lwir11']
    non_thermal_bands = ['red','green','blue','nir08']
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Step 1: Sentinel-2 data
    status_text.text("Processing Sentinel-2 data...")
    progress_bar.progress(15)
    
    
    summer_2024 = '2024-06-01/2024-09-01'
    sentinel_2_satellite = "sentinel-2-l2a"
    cloud_coverage = 30
    sentinel_2_bands = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    resolution = 10

    greensburg_sentinel_2_summer_2024_xarray = create_xarray_data(greensburg_location,summer_2024,sentinel_2_satellite,cloud_coverage,sentinel_2_bands,resolution)
    
    # get the median mosaic of the sentinel 2 summer data in greensburg
    greensburg_sentinel_2_summer_2024 = median_mosaic(greensburg_sentinel_2_summer_2024_xarray)
    
    # output the file
    output_file('sentinel_2_summer.tiff',greensburg_sentinel_2_summer_2024,greensburg_location,sentinel_2_bands,'created_data')
    
    
    sentinel_2_data = map_satellite_data(
        'created_data\sentinel_2_summer.tiff',
        location_df, 
        sentinel_2_bands
    )
    sentinel_2_rounded = create_rounded_data(
        pd.concat([location_df, sentinel_2_data], axis=1)
    )
    proximity_sentinel_2 = add_nearest_data(location_df, sentinel_2_rounded)
    
    # Step 2: Sentinel-1 data
    status_text.text("Processing Sentinel-1 data...")
    progress_bar.progress(30)
    
    
    sentinel_1 = "sentinel-1-grd"                 # Sentinel-1 GRD
    low_cloud_coverage = 0                        # Max 10% cloud cover
    sentinel_1_all_bands = ['vv','vh']            # Sentinel 1 bands
    resolution = 10                               # 10m resolution

    greensburg_sentinel_1_summer_xarray = sentinel_1_xarray(greensburg_location,summer_2024,sentinel_1,sentinel_1_all_bands)
    
    greensburg_sentinel_1_summer_2024 = median_mosaic(greensburg_sentinel_1_summer_xarray)
    
    output_file('sentinel_1_summer.tiff',greensburg_sentinel_1_summer_2024,greensburg_location,sentinel_1_all_bands,'created_data')
    
    sentinel_1_data = map_satellite_data(
        'created_data\sentinel_1_summer.tiff',
        location_df,
        sentinel_1_bands
    )
    sentinel_1_combined = pd.concat([location_df, sentinel_1_data], axis=1)
    sentinel_1_rounded = create_rounded_data(sentinel_1_combined)
    sentinel_1_mapped = add_nearest_data(location_df, sentinel_1_rounded)
    
    # Step 3: Landsat thermal data
    status_text.text("Processing Landsat thermal data...")
    progress_bar.progress(45)
    
    
    july_31 = '2024-06-25/2024-06-30'
    landsat = "landsat-c2-l2"
    cloud_coverage = 30
    thermal_bands = ['lwir11']
    resolution = 10

    greensburg_landsat_thermal_xarray = create_xarray_data(greensburg_location,july_31,landsat,cloud_coverage,thermal_bands,10)
    
    greensburg_landsat_thermal = median_mosaic(greensburg_landsat_thermal_xarray)
    
    # Scale Factors for the Surface Temperature band
    scale2 = 0.00341802
    offset2 = 149.0
    kelvin_celsius = 273.15 # convert from Kelvin to Celsius
    greensburg_landsat_thermal = greensburg_landsat_thermal.astype(float) * scale2 + offset2 - kelvin_celsius
    
    output_file('landsat_thermal_july_28.tiff',greensburg_landsat_thermal,greensburg_location,thermal_bands,'created_data')
    
    
    thermal_data = map_satellite_data(
        'created_data\landsat_thermal_july_28.tiff',
        location_df,
        thermal_bands
    )
    thermal_combined = pd.concat([location_df, thermal_data], axis=1)
    
    # Step 4: Landsat non-thermal data
    status_text.text("Processing Landsat non-thermal data...")
    progress_bar.progress(60)
    
    
    landsat = "landsat-c2-l2"
    cloud_coverage = 30
    non_thermal_bands = ['red','green','blue','nir08']
    resolution = 10

    greensburg_landsat_non_thermal_summer_xarray = create_xarray_data(greensburg_location,summer_2024,landsat,cloud_coverage,non_thermal_bands,10)
    
    greensburg_landsat_non_thermal_summer = median_mosaic(greensburg_landsat_non_thermal_summer_xarray)
    
    # Scale Factors for the RGB and NIR bands
    scale1 = 0.0000275
    offset1 = -0.2
    greensburg_landsat_non_thermal_summer[['red','blue','green','nir08']] = greensburg_landsat_non_thermal_summer[['red','blue','green','nir08']].astype(float) * scale1 + offset1
    
    output_file('landsat_non_thermal_summer.tiff', greensburg_landsat_non_thermal_summer, greensburg_location, non_thermal_bands,'created_data')
    
    
    non_thermal_data = map_satellite_data(
        'created_data\landsat_non_thermal_summer.tiff',
        location_df,
        non_thermal_bands
    )
    non_thermal_combined = pd.concat([location_df, non_thermal_data], axis=1)
    non_thermal_rounded = create_rounded_data(non_thermal_combined)
    non_thermal_mapped = add_nearest_data(location_df, non_thermal_rounded)
    
    # Step 5: LiDAR elevation data
    status_text.text("Processing LiDAR elevation data...")
    progress_bar.progress(75)
    
    greensburg_natural_elevation_dtm = create_lidar_data('3dep-lidar-dtm',greensburg_location,'2010-01-01/2024-01-01')
    
    lidar_file('lidar_natural_elevation_dtm.tiff',greensburg_natural_elevation_dtm,greensburg_location,'created_data')
    
    greensburg_natural_elevation_hag = create_lidar_data('3dep-lidar-hag',greensburg_location,'2010-01-01/2024-01-01')
    
    lidar_file('lidar_elevation_hag.tiff',greensburg_natural_elevation_hag,greensburg_location,'created_data')
    
    greensburg_natural_elevation_dsm = create_lidar_data('3dep-lidar-dsm',greensburg_location,'2010-01-01/2024-01-01')
    
    lidar_file('lidar_elevation_dsm.tiff',greensburg_natural_elevation_dsm,greensburg_location,'created_data')
    
    
    # DSM elevation
    dsm_data = map_satellite_data(
        'created_data\lidar_elevation_dsm.tiff',
        location_df,
        ['elevation']
    )
    dsm_combined = pd.concat([location_df, dsm_data], axis=1)
    dsm_combined = dsm_combined[dsm_combined['elevation'] > 0]
    dsm_mapped = add_nearest_data(location_df, create_rounded_data(dsm_combined))
    
    # DTM elevation
    dtm_data = map_satellite_data(
        'created_data\lidar_natural_elevation_dtm.tiff',
        location_df,
        ['elevation']
    )
    dtm_combined = pd.concat([location_df, dtm_data], axis=1)
    dtm_combined = dtm_combined[dtm_combined['elevation'] > 0]
    dtm_rounded = create_rounded_data(dtm_combined)
    dtm_mapped = add_nearest_data(location_df, dtm_rounded)
    
    # HAG elevation
    hag_data = map_satellite_data(
        'created_data\lidar_elevation_hag.tiff',
        location_df,
        ['elevation']
    )
    hag_combined = pd.concat([location_df, hag_data], axis=1)
    hag_combined = hag_combined[hag_combined['elevation'] > 0]
    hag_rounded = create_rounded_data(hag_combined)
    hag_mapped = add_nearest_data(location_df, hag_rounded)





    status_text.text("Preparing features for prediction...")
    progress_bar.progress(85)
    
    X = pd.DataFrame()
    X[sentinel_2_bands] = proximity_sentinel_2[sentinel_2_bands]
    X[sentinel_1_bands] = sentinel_1_mapped[sentinel_1_bands]
    X[thermal_bands] = thermal_combined[thermal_bands]
    X[non_thermal_bands] = non_thermal_mapped[non_thermal_bands]
    X['dsm elevation'] = dsm_mapped['elevation']
    X['dtm elevation'] = dtm_mapped['elevation']
    X['hag elevation'] = hag_mapped['elevation']




    status_text.text("Loading model and generating predictions...")
    progress_bar.progress(90)
    
    # Load pre-trained model
    model = joblib.load("rf_model_joblib.md")
    
    # Make predictions
    uhi_predictions = model.predict(X[model.feature_names_in_])
    
    # Create prediction dataframe
    prediction_df = pd.DataFrame({
        'Longitude': location_df['Longitude'],
        'Latitude': location_df['Latitude'],
        'UHI Values Prediction': uhi_predictions
    })





    status_text.text("Generating UHI intensity map...")
    progress_bar.progress(95)
    
    # Create GeoDataFrame
    uhi_gdf = gpd.GeoDataFrame(
        prediction_df['UHI Values Prediction'] * 80,
        geometry=gpd.points_from_xy(
            prediction_df['Longitude'], 
            prediction_df['Latitude']
        ),
        crs='EPSG:4326'
    )
    
    # Convert to Web Mercator
    uhi_gdf = uhi_gdf.to_crs(epsg=3857)
    
    # Create bounding box for plotting
    bbox_geom = box(min_lon, min_lat, max_lon, max_lat)
    bbox = gpd.GeoSeries([bbox_geom], crs="EPSG:4326").to_crs(epsg=3857)
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot UHI points colored by value
    uhi_gdf.plot(
        ax=ax,
        column='UHI Values Prediction',
        cmap='coolwarm',
        legend=True,
        markersize=100,
        alpha=0.015
    )
    
    # Set bounds and add basemap
    ax.set_xlim(bbox.total_bounds[[0, 2]])
    ax.set_ylim(bbox.total_bounds[[1, 3]])
    cx.add_basemap(ax, source=cx.providers.Esri.WorldImagery)
    
    plt.title("Urban Heat Island (UHI) Intensity in Greensburg, PA")
    
    # Display in Streamlit
    st.pyplot(fig)
    
    progress_bar.progress(100)
    status_text.text("Complete!")
    
    # Display statistics
    st.write("### UHI Prediction Statistics")
    st.write(f"Mean UHI Value: {prediction_df['UHI Values Prediction'].mean():.4f}")
    st.write(f"Max UHI Value: {prediction_df['UHI Values Prediction'].max():.4f}")
    st.write(f"Min UHI Value: {prediction_df['UHI Values Prediction'].min():.4f}")






    # Provide download button for predictions
    csv = prediction_df.to_csv(index=False)
    st.download_button(
        label="Download UHI Predictions as CSV",
        data=csv,
        file_name="uhi_predictions.csv",
        mime="text/csv"
    )





if map_data and map_data.get("last_active_drawing"):
    try:
        # All processing steps go here
        pass
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.write("Please ensure all required data files are present:")
        st.write("- sentinel_2_summer.tiff")
        st.write("- sentinel_1_summer.tiff")
        st.write("- landsat_thermal_july_28.tiff")
        st.write("- landsat_non_thermal_summer.tiff")
        st.write("- lidar_elevation_dsm.tiff")
        st.write("- lidar_natural_elevation_dtm.tiff")
        st.write("- lidar_elevation_hag.tiff")
        st.write("- rf_model_joblib.md")
else:
    st.info("👆 Draw a rectangle on the map to begin UHI prediction")

