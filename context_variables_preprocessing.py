import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
import warnings
from geopandas import GeoDataFrame
import rasterio
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial
import time
from itertools import product
from rasterio.features import geometry_mask
import sys
import os
import pycountry
from rasterio.mask import geometry_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from tqdm import tqdm
warnings.filterwarnings('ignore')

# Module-level function so multiprocessing.Pool can pickle it
def _extract_stats_for_polygon(args):
    """
    Extract raster statistics for a single polygon across all raster files.
    Assumes rasters are already in the same CRS as geometries.
    """
    poly_idx, geometry, raster_files, dir_path = args

    result = {
        'poly_idx': poly_idx,
        'GHS_count': 0,
        'GHS_coverage': 0.0,
        '_sum': 0.0,
        '_min': np.inf,
        '_max': -np.inf,
    }

    for raster_file in raster_files:
        filepath = dir_path + raster_file

        try:
            with rasterio.open(filepath) as src:
                nodata_value = src.nodata
                raster_data = src.read(1)
                raster_transform = src.transform

                # Create polygon mask
                polygon_mask = geometry_mask(
                    [geometry],
                    out_shape=raster_data.shape,
                    transform=raster_transform,
                    invert=True
                )

                # Apply valid data mask
                valid_mask = polygon_mask
                if nodata_value is not None:
                    valid_mask = polygon_mask & (raster_data != nodata_value)
                else:
                    valid_mask = polygon_mask & np.isfinite(raster_data)

                # Extract and accumulate statistics
                valid_data = raster_data[valid_mask]

                if len(valid_data) > 0:
                    result['_sum'] += np.sum(valid_data)
                    result['_min'] = min(result['_min'], np.min(valid_data))
                    result['_max'] = max(result['_max'], np.max(valid_data))
                    result['GHS_count'] += len(valid_data)

        except Exception as e:
            print(f"Error processing polygon {poly_idx} with {raster_file}: {e}")
            continue

    # Calculate final statistics
    if result['GHS_count'] > 0:
        result['GHS_mean'] = result['_sum'] / result['GHS_count']
        if result['_min'] != np.inf:
            result['GHS_min'] = result['_min']
        if result['_max'] != -np.inf:
            result['GHS_max'] = result['_max']
    else:
        result['GHS_mean'] = np.nan
        result['GHS_min'] = np.nan
        result['GHS_max'] = np.nan

    return result


def context_variables_preprocessing(year=2021):

    time_init = time.time()

    dir = "data/"

    # Check if processed file already exists for this year
    output_file = dir + f"dem_contextvariables_{year}.csv"
    if os.path.exists(output_file):
        print(f"Found existing context variables file for year {year}, loading from cache...")
        dem_out = pd.read_csv(output_file)
        print(f"Loaded {len(dem_out)} rows from {output_file}")
        return dem_out

    print(f"No cache found for year {year}, processing context variables...")

    municipalities_gdf = gpd.read_file(dir + "municipalities_map.shp", encoding='utf-8')
    municipalities_gdf.rename(inplace = True, columns = {"PRO_COM_T" : "istat"})

    dem = pd.read_stata(dir + "electricity_history.dta")
    dem.istat = dem.istat.astype(str).str[:-2].str.zfill(6)
    _total_pods = dem['pod'].nunique()
    print(f"[POD LOSS] Start: {_total_pods} unique pods in dem")

    cap_gdf = gpd.read_file(dir + "zipcode_map.shp")

    ## Spatial matching by municipality code / CAP

    multi_cap_cities = pd.read_csv(dir + f"income_multiplecap_{year}.csv", sep = ",", dtype = "str")
    multi_cap_cities.rename(inplace = True, columns = {"Codice Istat Comune" : "istat"})
    multi_cap_cities[["Year"]] = year

    dem_multiple_cap = dem[dem.CAP.astype("str").isin(pd.unique(multi_cap_cities.CAP))]
    dem_single_cap = dem[~dem.CAP.astype("str").isin(pd.unique(multi_cap_cities.CAP))]
    print(f"[POD LOSS] CAP split: {dem_multiple_cap['pod'].nunique()} multi-CAP + {dem_single_cap['pod'].nunique()} single-CAP = {dem_multiple_cap['pod'].nunique() + dem_single_cap['pod'].nunique()} (from {_total_pods})")

    dem_multiple_cap['CAP'] = dem_multiple_cap['CAP'].astype("str")
    dem_single_cap['CAP'] =  dem_single_cap['CAP'].astype("str")
    dem_single_cap['istat'] =  dem_single_cap['istat'].astype("str")

    cap_gdf_m = cap_gdf[~cap_gdf.CAP.isin(dem_single_cap.CAP)]
    dem_multiple_cap_m = pd.merge(dem_multiple_cap, cap_gdf_m[['CAP', 'geometry']], on = "CAP")
    dem_single_cap_m = pd.merge(dem_single_cap, municipalities_gdf[['istat', 'geometry']], on = "istat")
    print(f"[POD LOSS] After geometry merge: {dem_multiple_cap_m['pod'].nunique()} multi-CAP (lost {dem_multiple_cap['pod'].nunique() - dem_multiple_cap_m['pod'].nunique()}) + {dem_single_cap_m['pod'].nunique()} single-CAP (lost {dem_single_cap['pod'].nunique() - dem_single_cap_m['pod'].nunique()})")

    dem_multiple_cap_m = GeoDataFrame(dem_multiple_cap_m, geometry='geometry')
    dem_multiple_cap_m = dem_multiple_cap_m.to_crs("EPSG:4326")  # Transform to WGS84
    dem_multiple_cap_m['centroid'] = dem_multiple_cap_m['geometry'].centroid
    dem_multiple_cap_m['lat'] = dem_multiple_cap_m.centroid.y
    dem_multiple_cap_m['lon'] = dem_multiple_cap_m.centroid.x
    dem_multiple_cap_m.drop(columns=['geometry', 'centroid'], inplace = True)
    dem_multiple_cap_m = pd.DataFrame(dem_multiple_cap_m)

    dem_single_cap_m = GeoDataFrame(dem_single_cap_m, geometry='geometry')
    dem_single_cap_m = dem_single_cap_m.to_crs("EPSG:4326")  # Transform to WGS84
    dem_single_cap_m['centroid'] = dem_single_cap_m.geometry.centroid
    dem_single_cap_m['lat'] = dem_single_cap_m.centroid.y
    dem_single_cap_m['lon'] = dem_single_cap_m.centroid.x
    dem_single_cap_m.drop(columns=['geometry', 'centroid'], inplace = True)
    dem_single_cap_m = pd.DataFrame(dem_single_cap_m)

    ## INCOME

    single_cap_cities = pd.read_csv(dir + f"income_singlecap_{year}.csv", sep = ",", dtype = "str")
    single_cap_cities.rename(inplace = True, columns = {"Codice Istat Comune" : "istat"})
    single_cap_cities[["Year"]] = year

    single_cap_cities["mean_less_10k"] = single_cap_cities['Reddito complessivo da 0 a 10000 euro - Ammontare in euro'].fillna(0).astype(int)/single_cap_cities['Reddito complessivo da 0 a 10000 euro - Frequenza'].fillna(1).astype(int)
    single_cap_cities["mean_75k_120k"] = single_cap_cities['Reddito complessivo da 75000 a 120000 euro - Ammontare in euro'].fillna(0).astype(int)/single_cap_cities['Reddito complessivo da 75000 a 120000 euro - Frequenza'].fillna(1).astype(int)
    single_cap_cities["mean_more_120k"] = single_cap_cities['Reddito complessivo oltre 120000 euro - Ammontare in euro '].fillna(0).astype(int)/single_cap_cities['Reddito complessivo oltre 120000 euro - Frequenza'].fillna(1).astype(int)
    single_cap_cities["mean_55k_75k"] = single_cap_cities['Reddito complessivo da 55000 a 75000 euro - Ammontare in euro'].fillna(0).astype(int)/single_cap_cities['Reddito complessivo da 55000 a 75000 euro - Frequenza'].fillna(1).astype(int)
    single_cap_cities["mean_26k_55k"] = single_cap_cities['Reddito complessivo da 26000 a 55000 euro - Ammontare in euro'].fillna(0).astype(int)/single_cap_cities['Reddito complessivo da 26000 a 55000 euro - Frequenza'].fillna(1).astype(int)
    single_cap_cities["mean_10k_15k"] = single_cap_cities['Reddito complessivo da 10000 a 15000 euro - Ammontare in euro'].fillna(0).astype(int)/single_cap_cities['Reddito complessivo da 10000 a 15000 euro - Frequenza'].fillna(1).astype(int)
    single_cap_cities["mean_15k_26k"] = single_cap_cities['Reddito complessivo da 15000 a 26000 euro - Ammontare in euro'].fillna(0).astype(int)/single_cap_cities['Reddito complessivo da 15000 a 26000 euro - Frequenza'].fillna(1).astype(int)

    multi_cap_cities["mean_less_10k"] = multi_cap_cities['Reddito complessivo da 0 a 10000 euro - Ammontare in euro'].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo da 0 a 10000 euro - Frequenza'].fillna(1).astype(int)
    multi_cap_cities["mean_75k_120k"] = multi_cap_cities['Reddito complessivo da 75000 a 120000 euro - Ammontare in euro'].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo da 75000 a 120000 euro - Frequenza'].fillna(1).astype(int)
    multi_cap_cities["mean_more_120k"] = multi_cap_cities['Reddito complessivo oltre 120000 euro - Ammontare in euro '].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo oltre 120000 euro - Frequenza'].fillna(1).astype(int)
    multi_cap_cities["mean_55k_75k"] = multi_cap_cities['Reddito complessivo da 55000 a 75000 euro - Ammontare in euro'].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo da 55000 a 75000 euro - Frequenza'].fillna(1).astype(int)
    multi_cap_cities["mean_26k_55k"] = multi_cap_cities['Reddito complessivo da 26000 a 55000 euro - Ammontare in euro'].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo da 26000 a 55000 euro - Frequenza'].fillna(1).astype(int)
    multi_cap_cities["mean_10k_15k"] = multi_cap_cities['Reddito complessivo da 10000 a 15000 euro - Ammontare in euro'].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo da 10000 a 15000 euro - Frequenza'].fillna(1).astype(int)
    multi_cap_cities["mean_15k_26k"] = multi_cap_cities['Reddito complessivo da 15000 a 26000 euro - Ammontare in euro'].fillna(0).astype(int)/multi_cap_cities['Reddito complessivo da 15000 a 26000 euro - Frequenza'].fillna(1).astype(int)


    dem_single_cap_m_i = pd.merge(dem_single_cap_m, single_cap_cities[['istat', 'Reddito complessivo da 0 a 10000 euro - Frequenza', 'Reddito complessivo da 75000 a 120000 euro - Frequenza', 'Reddito complessivo oltre 120000 euro - Frequenza', 'Reddito complessivo da 55000 a 75000 euro - Frequenza', 'Reddito complessivo da 26000 a 55000 euro - Frequenza', 'Reddito complessivo da 10000 a 15000 euro - Frequenza', 'Reddito complessivo da 15000 a 26000 euro - Frequenza', "mean_less_10k", "mean_10k_15k", "mean_15k_26k", "mean_26k_55k", "mean_55k_75k", "mean_75k_120k", "mean_more_120k"]], on = "istat")
    dem_multiple_cap_m_i = pd.merge(dem_multiple_cap_m, multi_cap_cities[['CAP', 'Reddito complessivo da 0 a 10000 euro - Frequenza', 'Reddito complessivo da 75000 a 120000 euro - Frequenza', 'Reddito complessivo oltre 120000 euro - Frequenza', 'Reddito complessivo da 55000 a 75000 euro - Frequenza', 'Reddito complessivo da 26000 a 55000 euro - Frequenza', 'Reddito complessivo da 10000 a 15000 euro - Frequenza', 'Reddito complessivo da 15000 a 26000 euro - Frequenza', "mean_less_10k", "mean_10k_15k", "mean_15k_26k", "mean_26k_55k", "mean_55k_75k", "mean_75k_120k", "mean_more_120k"]], on = "CAP")
    print(f"[POD LOSS] After income merge: {dem_single_cap_m_i['pod'].nunique()} single-CAP (lost {dem_single_cap_m['pod'].nunique() - dem_single_cap_m_i['pod'].nunique()}) + {dem_multiple_cap_m_i['pod'].nunique()} multi-CAP (lost {dem_multiple_cap_m['pod'].nunique() - dem_multiple_cap_m_i['pod'].nunique()})")

    dem_geom = pd.concat([
        dem_multiple_cap_m_i,
        dem_single_cap_m_i
    ])
    print(f"[POD LOSS] After concat (geom+income): {dem_geom['pod'].nunique()} pods (lost {_total_pods - dem_geom['pod'].nunique()} from start)")

    dem_geom.rename(inplace = True, columns = {'Reddito complessivo da 0 a 10000 euro - Frequenza' : f'freq_less_10k_{year}',
                                                    'Reddito complessivo da 10000 a 15000 euro - Frequenza' : f'freq_10k_15k_{year}',
                                                    'Reddito complessivo da 15000 a 26000 euro - Frequenza' : f'freq_15k_26k_{year}',
                                                    'Reddito complessivo da 26000 a 55000 euro - Frequenza' : f'freq_26k_55k_{year}',
                                                    'Reddito complessivo da 55000 a 75000 euro - Frequenza' : f'freq_55k_75k_{year}',
                                                    'Reddito complessivo da 75000 a 120000 euro - Frequenza' : f'freq_75k_120k_{year}',
                                                    'Reddito complessivo oltre 120000 euro - Frequenza' : f'freq_more_120k_{year}'
                                                    })

    freq_cols = dem_geom.filter(like="freq_").columns
    dem_geom[freq_cols] = dem_geom[freq_cols].fillna(0).astype(int)

    dem_geom['total'] = dem_geom.filter(like="freq_").sum(axis=1)

    for col in freq_cols:
        dem_geom[col] = dem_geom[col]/dem_geom['total']


    ## GREEN VIEW INDEX

    # Municipality-level GVI (single-CAP municipalities, merge on istat)
    gvi_comuni = pd.read_csv(dir + "GVI_stats_comuni_2016_2023.csv")
    gvi_comuni = gvi_comuni[gvi_comuni["PRO_COM_T"].notna()].copy()
    gvi_comuni["istat"] = (gvi_comuni["PRO_COM_T"].astype(str)
                           .str.split(".").str[0].str.zfill(6))
    _gvi_comuni_cols = gvi_comuni.filter(like="GVI_mean_").columns
    gvi_comuni["GVI_mean"] = gvi_comuni[_gvi_comuni_cols].mean(axis=1)
    gvi_comuni = gvi_comuni[["istat", "GVI_mean"]].dropna(subset=["GVI_mean"])

    # CAP-level GVI (multi-CAP municipalities, merge on CAP)
    gvi_cap_data = pd.read_csv(dir + "GVI_stats_cap_2016_2023.csv")
    gvi_cap_data["CAP"] = gvi_cap_data["CAP"].astype(str).str.zfill(5)
    _gvi_cap_cols = gvi_cap_data.filter(like="GVI_mean_").columns
    gvi_cap_data["GVI_mean"] = gvi_cap_data[_gvi_cap_cols].mean(axis=1)
    gvi_cap_data = gvi_cap_data[["CAP", "GVI_mean"]].dropna(subset=["GVI_mean"])

    # Auxiliary dataframe for istat/CAP - variable mapping

    mun_geom = pd.merge(dem_single_cap_m[['ccontract', 'istat']], municipalities_gdf[['istat', 'geometry']], on = "istat")
    mun_geom = mun_geom[~mun_geom.geometry.isna()]
    mun_geom[['CAP']] = ""
    mun_geom = GeoDataFrame(mun_geom, geometry='geometry')
    mun_geom = mun_geom.to_crs("WGS 84")

    cap_geom = pd.merge(dem_multiple_cap[['ccontract', 'CAP']], cap_gdf[['CAP', 'geometry']], on = "CAP")
    cap_geom = cap_geom[~cap_geom.geometry.isna()]
    cap_geom[['istat']] = ""
    cap_geom = GeoDataFrame(cap_geom, geometry='geometry')
    cap_geom = cap_geom.to_crs("WGS 84")

    mun_cap_all = pd.concat([mun_geom,cap_geom], axis = 0)
    mun_cap_all = GeoDataFrame(mun_cap_all, geometry='geometry')

    mun_cap_geom = pd.concat([
        mun_cap_all[~(mun_cap_all.istat == "")].drop_duplicates(subset=["istat"]), 
        mun_cap_all[~(mun_cap_all.CAP == "")].drop_duplicates(subset=["CAP"])
    ])

    dem_geom.istat = dem_geom.istat.astype(str)
    mun_geom.istat = mun_geom.istat.astype(str)

    dem_geom_istat = dem_geom[dem_geom.ccontract.isin(mun_cap_all[~(mun_cap_all.istat == "")].ccontract)]
    dem_geom_CAP = dem_geom[dem_geom.ccontract.isin(mun_cap_all[~(mun_cap_all.CAP == "")].ccontract)]
    _before_filter = dem_geom['pod'].nunique()

    dem_geom = pd.concat([dem_geom_istat, dem_geom_CAP])
    print(f"[POD LOSS] After mun_cap_all filter: {dem_geom['pod'].nunique()} pods (lost {_before_filter - dem_geom['pod'].nunique()})")


    # URBANISATION (AVERAGE BUILT SURFACE)
    def extract_raster_stats_parallel(gdf, raster_files, dir_path, n_workers=None):
        """
        Extract raster statistics for each polygon using parallel processing.
        """
        if n_workers is None:
            n_workers = max(1, cpu_count() - 1)
        
        start_time = time.time()
        
        print("="*70)
        print("PARALLEL RASTER STATISTICS EXTRACTION")
        print("="*70)
        print(f"Number of polygons: {len(gdf)}")
        print(f"Number of raster files: {len(raster_files)}")
        print(f"Number of workers: {n_workers}")
        print(f"CRS: {gdf.crs}")
        print("="*70)
        
        # Create arguments for each polygon
        args_list = [
            (poly_idx, row.geometry, raster_files, dir_path)
            for poly_idx, row in gdf.iterrows()
        ]
        
        # Process polygons in parallel with progress tracking
        print("\nProcessing polygons...")
        print("-" * 70)
        
        with Pool(n_workers) as pool:
            results = list(tqdm(
                pool.imap_unordered(_extract_stats_for_polygon, args_list, chunksize=5),
                total=len(args_list),
                desc="Polygons processed",
                unit="polygon"
            ))
        
        elapsed = time.time() - start_time
        
        # Convert results to dataframe and merge
        print(f"\nMerging results...")
        results_df = pd.DataFrame(results)
        gdf_result = gdf.copy()
        
        for col in ['GHS_mean', 'GHS_min', 'GHS_max', 'GHS_count']:
            gdf_result[col] = results_df[col].values
        
        # Print summary
        print("\n" + "="*70)
        print("EXTRACTION COMPLETE")
        print("="*70)
        print(f"Total time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
        print(f"Average time per polygon: {elapsed/len(gdf):.4f} seconds")
        print(f"Polygons processed: {len(gdf_result)}")
        print("\nStatistics summary:")
        print(gdf_result[['GHS_mean', 'GHS_min', 'GHS_max', 'GHS_count']].describe())
        print("="*70)
        
        return gdf_result


    # Main execution
    ghs_files = [
        "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R4_C19.tif",
        "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R4_C20.tif",
        "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R5_C19.tif",
        "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100_V1_0_R5_C20.tif",
    ]

    print("="*70)
    print("EXTRACTING GHS DATA FOR POLYGONS (PARALLEL)")
    print("="*70)

    # Ensure GDF is in same CRS as rasters (ESRI:54009) for processing
    original_crs = mun_cap_geom.crs
    print(f"\nInput CRS: {original_crs}")

    if original_crs != "ESRI:54009":
        print(f"Converting from {original_crs} to ESRI:54009 for processing...")
        mun_geom_processing = mun_cap_geom.to_crs("ESRI:54009")
        print(f"✓ Conversion complete")
    else:
        mun_geom_processing = mun_cap_geom.copy()
        print(f"✓ Already in ESRI:54009, no conversion needed")

    # Run parallel extraction
    print(f"\n")
    gdf_result_urb = extract_raster_stats_parallel(
        mun_geom_processing, 
        ghs_files, 
        dir,
        n_workers=None
    )

    gdf_result_urb = gdf_result_urb.to_crs("WGS 84")
    gdf_result_urb.rename(columns={"GHS_mean": "urbanization"}, inplace=True)


    dem_geom_u_istat = pd.merge(dem_geom_istat, gdf_result_urb[['istat', 'urbanization']], on = "istat")
    dem_geom_u_CAP = pd.merge(dem_geom_CAP, gdf_result_urb[~(gdf_result_urb.CAP == "")][['CAP', 'urbanization']], on = "CAP")
    print(f"[POD LOSS] After urbanization merge: {dem_geom_u_istat['pod'].nunique()} istat (lost {dem_geom_istat['pod'].nunique() - dem_geom_u_istat['pod'].nunique()}) + {dem_geom_u_CAP['pod'].nunique()} CAP (lost {dem_geom_CAP['pod'].nunique() - dem_geom_u_CAP['pod'].nunique()})")

    # BUILDING VINTAGE

    def load_dbsm_data(iso_code, dbsm_file):
        """
        Load DBSM (Digital Building Surface Model) vector buildings.
        
        Parameters:
        -----------
        iso_code : str
            ISO3 country code (e.g., 'ITA' for Italy)
        dbsm_folder : str
            Path to DBSM folder
        
        Returns:
        --------
        GeoDataFrame
            DBSM buildings geodataframe
        """
        
        # Get country name from ISO code
        dbsm_path = os.path.join(dbsm_file)
        
        print(f"Found DBSM file: {dbsm_file}")
        print(f"Loading from: {dbsm_path}")
        
        # Read the geopackage
        dbsm = gpd.read_file(dbsm_path)
        
        print(f"Loaded {len(dbsm)} buildings")
        print(f"CRS: {dbsm.crs}")
        print(f"Columns: {list(dbsm.columns)}")
        print(f"Epoch values: {dbsm['epoch'].unique()}")
        
        return dbsm


    def aggregate_dbsm_to_municipalities(mun_gdf, dbsm_gdf, aggregation_columns=['epoch', 'height', 'area', 'use']):
        """
        Spatially join DBSM buildings to municipal polygons and compute aggregations.
        
        Parameters:
        -----------
        mun_gdf : GeoDataFrame
            Municipal polygons (mun_cap_geom) with 'istat' and 'cap' columns
        dbsm_gdf : GeoDataFrame
            DBSM building polygons
        aggregation_columns : list
            Columns to aggregate (compute mean, count, etc.)
        
        Returns:
        --------
        GeoDataFrame
            Municipal polygons with aggregated DBSM statistics, preserving 'istat' and 'cap'
        """
        
        print("\n" + "="*70)
        print("SPATIAL JOIN: BUILDINGS TO MUNICIPALITIES")
        print("="*70)
        print(f"Municipal polygons: {len(mun_gdf)}")
        print(f"DBSM buildings: {len(dbsm_gdf)}")
        
        # Ensure same CRS
        if mun_gdf.crs != dbsm_gdf.crs:
            print(f"\nReprojecting DBSM from {dbsm_gdf.crs} to {mun_gdf.crs}")
            dbsm_gdf = dbsm_gdf.to_crs(mun_gdf.crs)
        
        # Reset index to ensure clean mapping
        mun_gdf = mun_gdf.reset_index(drop=True)
        
        # Spatial join: which municipality contains each building?
        print("\nPerforming spatial join...")
        joined = gpd.sjoin(dbsm_gdf[['epoch', 'geometry']], 
                        mun_gdf[['istat', 'CAP', 'geometry']], 
                        how='left', 
                        predicate='within')
        
        print(f"Buildings assigned to municipalities: {joined['index_right'].notna().sum()}")
        
        # Group by municipal polygon index and compute statistics
        print("\nAggregating statistics by municipality...")
        
        aggregations = {
            'epoch': ['mean', 'std']
        }
        
        # Group and aggregate
        grouped = joined.groupby('index_right').agg(aggregations)
        
        # Flatten column names
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        
        print(f"Municipalities with buildings: {len(grouped)}")
        
        # Start with original municipal geodataframe
        result = mun_gdf.copy()
        
        # Initialize new columns with NaN
        for col in grouped.columns:
            result[f'DBSM_{col}'] = np.nan
        
        # Assign aggregated values by index alignment
        for mun_idx in grouped.index:
            for col in grouped.columns:
                result.at[mun_idx, f'DBSM_{col}'] = grouped.at[mun_idx, col]
        print(f"New DBSM columns: {[col for col in result.columns if col.startswith('DBSM_')]}")
        
        return result


    iso_code = 'italy'  # Italy as example
    dbsm_file = os.environ.get("IRL_SM_DBSM_FILE", "data/dbsm-v2-italy-R2025.gpkg")

    print("\n" + "="*70)
    print("DBSM BUILDINGS TO MUNICIPALITIES AGGREGATION")
    print("="*70)

    # Load DBSM buildings
    print("\nLoading DBSM buildings...")
    dbsm = gpd.read_file(dbsm_file)
    print(f"Loaded {len(dbsm)} buildings")
    print(f"CRS: {dbsm.crs}")
    print(f"Columns: {list(dbsm.columns)}")
    print(f"Epoch values: {dbsm['epoch'].unique()}")

    dbsm = dbsm[dbsm['epoch'] != 0]
    print(f"After filtering epoch 0: {len(dbsm)} buildings remaining")

    # Translate epoch codes to midpoint construction years:
    # 1 → pre-1980 (1950), 2 → 1980–1990 (1985), 3 → 1990–2000 (1995),
    # 4 → 2000–2010 (2005), 5 → 2010–2020 (2015)
    epoch_to_year = {1: 1950, 2: 1985, 3: 1995, 4: 2005, 5: 2015}
    dbsm['epoch'] = dbsm['epoch'].map(epoch_to_year)
    print(f"Epoch values after translation: {sorted(dbsm['epoch'].dropna().unique())}")

    if dbsm is not None:
        # Assuming mun_cap_geom is already loaded from previous GHS extraction
        # If not, load it first:

        
        if 'mun_cap_geom' in locals():
            # Aggregate DBSM buildings to municipalities
            gdf_result_vintage = aggregate_dbsm_to_municipalities(
                mun_cap_geom,
                dbsm,
                aggregation_columns=['epoch']
            )
            print(gdf_result_vintage.head())
            
            print("\nDBSM columns in result:")
            dbsm_cols = [col for col in gdf_result_vintage.columns if col.startswith('DBSM_')]
            for col in dbsm_cols:
                print(f"  {col}")
            
            # Save results if needed

        else:
            print("Error: mun_cap_geom not found. Please load it first.")
    else:
        print("Error loading DBSM data")

    gdf_result_vintage_ = pd.DataFrame(gdf_result_vintage)
    gdf_result_vintage_.rename(columns = {"DBSM_epoch_mean" : "vintage_mean", "DBSM_epoch_std" : "vintage_std"}, inplace = True)

    dem_geom_uv_istat = pd.merge(dem_geom_u_istat, gdf_result_vintage_[~(gdf_result_vintage_.istat == "")][['istat', 'vintage_mean', 'vintage_std']], on = "istat")
    dem_geom_uv_CAP = pd.merge(dem_geom_u_CAP, gdf_result_vintage_[~(gdf_result_vintage_.CAP == "")][['CAP', 'vintage_mean', 'vintage_std']], on = "CAP")
    print(f"[POD LOSS] After vintage merge: {dem_geom_uv_istat['pod'].nunique()} istat (lost {dem_geom_u_istat['pod'].nunique() - dem_geom_uv_istat['pod'].nunique()}) + {dem_geom_uv_CAP['pod'].nunique()} CAP (lost {dem_geom_u_CAP['pod'].nunique() - dem_geom_uv_CAP['pod'].nunique()})")

    _before_gvi_istat = dem_geom_uv_istat['pod'].nunique()
    dem_geom_uvg_istat = pd.merge(dem_geom_uv_istat, gvi_comuni, on="istat")
    print(f"[POD LOSS] After GVI merge (istat): {dem_geom_uvg_istat['pod'].nunique()} pods "
          f"(lost {_before_gvi_istat - dem_geom_uvg_istat['pod'].nunique()})")

    _before_gvi_CAP = dem_geom_uv_CAP['pod'].nunique()
    dem_geom_uvg_CAP = pd.merge(dem_geom_uv_CAP, gvi_cap_data, on="CAP")
    print(f"[POD LOSS] After GVI merge (CAP): {dem_geom_uvg_CAP['pod'].nunique()} pods "
          f"(lost {_before_gvi_CAP - dem_geom_uvg_CAP['pod'].nunique()})")

    dem_geom_out = pd.concat([dem_geom_uvg_istat, dem_geom_uvg_CAP])
    print(f"[POD LOSS] Final output: {dem_geom_out['pod'].nunique()} pods (lost {_total_pods - dem_geom_out['pod'].nunique()} from {_total_pods} total, {(_total_pods - dem_geom_out['pod'].nunique())/_total_pods*100:.1f}%)")
    dem_out = dem_geom_out[["pod", "ccontract", "CAP", "istat", 'lat', 'lon',
        f'freq_less_10k_{year}', f'freq_10k_15k_{year}', f'freq_15k_26k_{year}', f'freq_26k_55k_{year}',
        f'freq_55k_75k_{year}', f'freq_75k_120k_{year}', f'freq_more_120k_{year}', 'total',
        'mean_less_10k', 'mean_10k_15k', 'mean_15k_26k', 'mean_26k_55k',
        'mean_55k_75k', 'mean_75k_120k', 'mean_more_120k',
        'GVI_mean', 'urbanization', 'vintage_mean', 'vintage_std']]

    print(f"Total time for context_variables_preprocessing: {time.time() - time_init}")

    output_file = dir + f"dem_contextvariables_{year}.csv"
    dem_out.to_csv(output_file, index=False)
    print(f"Saved context variables to {output_file}")

    return dem_out

    # dem_geom_v = pd.concat([pd.merge(dem_geom, gdf_result_vintage[~(gdf_result_vintage.istat == "")][['istat', 'vintage_mean', 'vintage_std']], on = "istat"),
    #             pd.merge(dem_geom, gdf_result_vintage[~(gdf_result_vintage.CAP == "")][['CAP', 'vintage_mean', 'vintage_std']], on = "CAP")])

