import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
from matplotlib.patches import Circle
import matplotlib.cm as cm

def cluster_map(cluster_df, clusters, aggregation_factor=100, pie_size_scale=1.0, cluster_color_map=None):
    """
    Plot clusters on Italy map with pie charts showing cluster composition.
    
    Parameters:
    -----------
    cluster_df : DataFrame with 'lon', 'lat', 'cluster' columns
    clusters : array of cluster labels
    aggregation_factor : int, default=100
        Scale factor for aggregating nearby points. Higher values = more aggregation.
        Points are grouped by rounding coordinates to (6 - log10(factor)) decimal places.
    pie_size_scale : float, default=1.0
        Multiplier for pie chart sizes. Use smaller values (e.g., 0.3-0.5) for smaller pies.
    """
    
    # Load Italy boundaries
    try:
        world = gpd.read_file(
            'https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip'
        )
        italy = world[world.NAME == 'Italy']
        
        try:
            italy_regions = gpd.read_file(
                'https://raw.githubusercontent.com/openpolis/geojson-italy/master/geojson/limits_IT_regions.geojson'
            )
            has_regions = True
            # Create a unified Italy shape for point-in-polygon check
            italy_shape = italy_regions.unary_union
        except:
            italy_regions = None
            has_regions = False
            italy_shape = italy.geometry.iloc[0] if italy is not None else None
    except Exception as e:
        print(f"Could not load shapefile: {e}")
        italy = None
        italy_regions = None
        has_regions = False
        italy_shape = None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 14))
    
    # Plot Italy boundaries
    if has_regions and italy_regions is not None:
        italy_regions.boundary.plot(ax=ax, linewidth=0.8, edgecolor='gray',
                                   alpha=0.7, zorder=1)
        italy_regions.plot(ax=ax, facecolor='none', edgecolor='gray',
                          linewidth=1.5, zorder=1)
    elif italy is not None:
        italy.boundary.plot(ax=ax, linewidth=1.5, edgecolor='gray', zorder=1)
    
    # Get unique clusters and assign colors
    unique_clusters = np.unique(clusters)
    if cluster_color_map is not None:
        cluster_colors = cluster_color_map
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_clusters), 1)))
        cluster_colors = {cid: colors[i] for i, cid in enumerate(unique_clusters)}
    
    # Calculate grid size for aggregation
    # aggregation_factor controls the size of the grid cell
    # Higher values = larger grid cells = more aggregation
    grid_size = aggregation_factor / 100.0  # Scale factor in degrees
    
    # Group by location and count clusters
    from collections import defaultdict
    from shapely.geometry import Point
    location_clusters = defaultdict(list)
    
    for _, row in cluster_df.iterrows():
        # Round to nearest grid cell
        grid_lon = np.round(row['lon'] / grid_size) * grid_size
        grid_lat = np.round(row['lat'] / grid_size) * grid_size
        loc_key = (round(grid_lon, 4), round(grid_lat, 4))
        location_clusters[loc_key].append(row['cluster'])
    
    # Filter to keep only locations inside Italy
    if italy_shape is not None:
        filtered_locations = {}
        for (lon, lat), cluster_list in location_clusters.items():
            point = Point(lon, lat)
            if italy_shape.contains(point) or italy_shape.boundary.distance(point) < 0.1:
                filtered_locations[(lon, lat)] = cluster_list
        location_clusters = filtered_locations
    
    print(f"Aggregated {len(cluster_df)} points into {len(location_clusters)} locations inside Italy")
    
    # Plot pie charts at each location
    for (lon, lat), cluster_list in location_clusters.items():
        cluster_counts = {}
        for c in cluster_list:
            cluster_counts[c] = cluster_counts.get(c, 0) + 1
        
        # Size based on number of points
        n_points = len(cluster_list)
        base_size = 0.1 + 0.05 * np.log(n_points + 1)  # Scale size logarithmically
        size = base_size * pie_size_scale  # Apply user's scale factor
        
        # Create pie chart
        clusters_sorted = sorted(cluster_counts.keys())
        sizes = [cluster_counts[c] for c in clusters_sorted]
        pie_colors = [cluster_colors[c] for c in clusters_sorted]
        
        # Draw pie chart
        wedges, _ = ax.pie(sizes, colors=pie_colors, center=(lon, lat), 
                          radius=size, wedgeprops=dict(width=size, 
                          edgecolor='white', linewidth=0.5))
        for wedge in wedges:
            wedge.set_zorder(2)
    
    # Create legend
    for cluster_id in unique_clusters:
        ax.scatter([], [], c=[cluster_colors[cluster_id]], 
                  label=f'Cluster {cluster_id}', s=100, alpha=0.8)
    
    # Set plot properties
    ax.set_xlim(6, 19)
    ax.set_ylim(35.5, 47.8)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.legend(loc='upper right', framealpha=0.95, bbox_to_anchor=(0.80, 0.92), fontsize=14)
    ax.grid(alpha=0.3, zorder=0)
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig(f'clusters_map_agg{aggregation_factor}_size{pie_size_scale}.pdf', dpi=300, bbox_inches='tight')
    print(f"Saved clusters_map_agg{aggregation_factor}_size{pie_size_scale}.pdf with {len(cluster_df)} pods")
    plt.show()


def cluster_map_province(cluster_df, clusters, data_dir='data/', cluster_color_map=None):
    """
    Province-level choropleth coloured by dominant cluster.

    Parameters:
    -----------
    cluster_df : DataFrame with 'lon', 'lat', 'cluster' columns
    clusters : array of cluster labels
    data_dir : str
        Path to the data directory containing municipalities_map.shp
    """
    import os
    from matplotlib.colors import ListedColormap, BoundaryNorm

    # Build province polygons by dissolving municipalities on the first 3 digits of ISTAT
    mun = gpd.read_file(os.path.join(data_dir, "municipalities_map.shp"), encoding='utf-8')
    mun = mun.rename(columns={"PRO_COM_T": "istat"})[['istat', 'geometry']].to_crs("EPSG:4326")
    mun['prov'] = mun['istat'].str[:3]
    province_polys = mun.dissolve(by='prov', as_index=False)[['prov', 'geometry']]

    # Assign colours (same palette as cluster_map)
    unique_clusters = np.unique(clusters)
    if cluster_color_map is not None:
        cluster_colors = cluster_color_map
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique_clusters), 1)))
        cluster_colors = {cid: colors[i] for i, cid in enumerate(unique_clusters)}
    cluster_to_int = {cid: i for i, cid in enumerate(unique_clusters)}

    # Build GeoDataFrame of PODs (drop rows without location)
    df = cluster_df[['lat', 'lon', 'cluster']].dropna(subset=['lat', 'lon'])
    points_gdf = gpd.GeoDataFrame(
        df.reset_index(drop=True),
        geometry=gpd.points_from_xy(df['lon'], df['lat']),
        crs="EPSG:4326"
    )

    # Spatial join: assign each POD to a province
    joined = gpd.sjoin(points_gdf, province_polys[['prov', 'geometry']], how='left', predicate='within')

    # Dominant cluster per province (highest POD count)
    prov_dominant = (
        joined.dropna(subset=['prov'])
        .groupby('prov')['cluster']
        .agg(lambda x: x.value_counts().idxmax())
        .reset_index()
        .rename(columns={'cluster': 'dominant_cluster'})
    )

    province_polys = province_polys.merge(prov_dominant, on='prov', how='left')
    province_polys['cluster_int'] = province_polys['dominant_cluster'].map(cluster_to_int)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 14))

    # Gray background for provinces without data
    province_polys[province_polys['cluster_int'].isna()].plot(
        ax=ax, facecolor='#e0e0e0', edgecolor='#aaaaaa', linewidth=0.4, zorder=1
    )

    # Coloured provinces with data
    cmap_list = ListedColormap([cluster_colors[cid] for cid in unique_clusters])
    norm = BoundaryNorm(np.arange(-0.5, len(unique_clusters)), len(unique_clusters))
    has_data = province_polys.dropna(subset=['cluster_int'])
    if len(has_data):
        has_data.plot(
            column='cluster_int', ax=ax,
            cmap=cmap_list, norm=norm,
            edgecolor='gray', linewidth=0.5,
            legend=False, zorder=2
        )

    # Overlay individual POD dots colored by cluster
    for cid in unique_clusters:
        pts = points_gdf[points_gdf['cluster'] == cid]
        ax.scatter(pts.geometry.x, pts.geometry.y,
                   color=cluster_colors[cid], s=0.3, alpha=0.7, zorder=3)

    # Legend
    for cid in unique_clusters:
        ax.scatter([], [], c=[cluster_colors[cid]], label=f'Cluster {cid}', s=100, alpha=0.9)

    ax.set_xlim(6, 19)
    ax.set_ylim(35.5, 47.8)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.legend(loc='upper right', framealpha=0.95, bbox_to_anchor=(0.80, 0.92), fontsize=14)
    ax.grid(alpha=0.3, zorder=0)
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    plt.savefig('clusters_map_province.pdf', dpi=300, bbox_inches='tight')
    print(f"Saved clusters_map_province.pdf ({len(has_data)} provinces with data)")
    plt.show()


