'''

In this code you can choose which fire you want to represent, by changing the variable "fire_name". These are the different options:
- ribera-2019
- pont-vilomara-2022
- artesa-2022
- pauls-2025

There is no available official map for the 2025 wildfires, so there will be no option to compare.

The comparison, and then the classification report will depend greatly on how many municipalities has the fire affected.
To make the comparison, the real fire polygons has been used, but only for the main town, which may not represent the whole fire.
For instance, it will work well for the fires artesa-2022 and pont-vilomara-2022 because the fires took place mainly in that town.


'''


import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from skimage import io
from skimage.morphology import binary_opening, binary_closing, disk

import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform

import geopandas as gpd


from utils_final_project import NBR, dNBR, RdNBR, create_burn_mask, apply_morphology, Kmeans_segmentation, analysis_comparison, mapping_severity_class



fire_name = "pauls-2025"


town = {
    "ribera-2019": "LA TORRE DE L'ESPANYOL",
    "pont-vilomara-2022": "EL PONT DE VILOMARA I ROCAFORT",
    "artesa-2022": "ARTESA DE SEGRE",
    "pauls-2025": "PAÜLS"
}


town_name = town.get(fire_name, "Unknown")

print(town_name)  # Imprime: El Pont de Vilomara

# Reading of images of bands B8A and B12 pre and post fires from Sentinel-2
# These images have a native resolution of 20 meters per pixel, but since they were obtained by zooming, the final and real resolution will be computed later
img_b8a_pre = io.imread("../database/" + fire_name + "/SENTINEL/B8A_Pre.tiff")
img_b12_pre = io.imread("../database/" + fire_name + "/SENTINEL/B12_Pre.tiff")
img_b8a_post = io.imread("../database/" + fire_name + "/SENTINEL/B8A_Post.tiff")
img_b12_post = io.imread("../database/" + fire_name + "/SENTINEL/B12_Post.tiff")



# Creation of different values
NBR_pre  = NBR(img_b8a_pre, img_b12_pre)
NBR_post = NBR(img_b8a_post, img_b12_post)
dNBR_    = dNBR(NBR_pre, NBR_post)
RdNBR_   = RdNBR(dNBR_, NBR_pre)

fig, axes = plt.subplots(2, 2, figsize = (12, 12))
axes[0, 0].imshow(NBR_pre, cmap = 'RdBu')
axes[0, 0].set_title('NBR Before Fire')

axes[0, 1].imshow(NBR_post, cmap = 'RdBu') # Mapa de color divergente útil para cambios
axes[0, 1].set_title('NBR Post Fire')

axes[1, 0].imshow(dNBR_, cmap = 'RdBu')
axes[1, 0].set_title('dNBR')

axes[1, 1].imshow(RdNBR_, cmap = 'RdBu')
axes[1, 1].set_title('Relative dNBR')

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.savefig("../results/" + fire_name + "/Normalized_Burning_Rates", dpi = 300, bbox_inches='tight')

height, width = img_b8a_pre.shape[:2]

# Selecting the component and reshaping to a column vector
selected_filter = RdNBR_.reshape(-1, 1)

# By defining 2 classes, we only care about fire or no fire
n_clases = 2
kmeans = KMeans(n_clusters=n_clases, random_state=10, n_init=10)
plane_clusters = kmeans.fit_predict(selected_filter)

# Restructuring the result to the original image format
severity_map = plane_clusters.reshape((height, width))



# Find the mean PC value for each cluster
mean = [selected_filter[plane_clusters == i].mean() for i in range(n_clases)]

ordered_indexs = np.argsort(mean)

# New map with fire or no fire
ordered_severity_map = np.zeros_like(severity_map)
for new_label, old_label in enumerate(ordered_indexs):
    ordered_severity_map[severity_map == old_label] = new_label


# Mean dNBR for clusters 0 and 1
dnbr_mean_cluster_0 = dNBR_[ordered_severity_map == 0].mean()
dnbr_mean_cluster_1 = dNBR_[ordered_severity_map == 1].mean()

# Fire cluster is the one with higher dNBR mean
if dnbr_mean_cluster_1 > dnbr_mean_cluster_0:
    fire_cluster = 1
else:
    fire_cluster = 0

print(f"Cluster identified as fire is: {fire_cluster}")

dnbr_thr = 0.15 # According to USGS 0.15

clean_pixel = create_burn_mask(ordered_severity_map, fire_cluster, dNBR_, dnbr_threshold=dnbr_thr)


final_fire_map = apply_morphology(clean_pixel, radius_open=3, radius_close=1)


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Selected pixels (K-means + dNBR)")
plt.imshow(clean_pixel, cmap='gray')

plt.subplot(1, 2, 2)
plt.title("Post-morphology final map")
plt.imshow(final_fire_map, cmap='gray')
plt.savefig("../results/" + fire_name + "/before_vs_after_morphology.png", dpi = 300, bbox_inches='tight')



# By using rasterio, it is possible to get the information on the real dimensions for each pixel
with rasterio.open("../database/" + fire_name + "/SENTINEL/B12_Pre.tiff") as src:
    banda = src.read(1)

    print("Transformation matrix:")
    print(src.transform)
    print("-" * 40)
    
    pixel_width = src.transform.a
    pixel_height = abs(src.transform.e)
    
    print(f"Real pixel widht (units): {pixel_width}")
    print(f"Real pixel height (units):: {pixel_height}")

    lon = src.transform.c
    lat = src.transform.f
    
    print(f"Longitude: {lon:.6f}°")
    print(f"Latitude: {lat:.6f}°")


# How many pixels are marked as burned
total_burned_pixels = np.sum(final_fire_map)

meters_per_degree_lat = 111120
meters_per_degree_lon = 111320 * abs(math.cos(lat)) # lat is latitude determined by the image selected

# Real size of the pixels in meters
width_meters = pixel_width * meters_per_degree_lon
heigth_meters  = pixel_height * meters_per_degree_lat

# Pixel area (m²)
area_pixel_m2 = width_meters * heigth_meters

total_area_m2 = total_burned_pixels * area_pixel_m2
total_area_ha = total_area_m2 / 10000 # 1 ha = 10^4 m

print("-" * 45)
print(f"Affected surface:")
print("-" * 45)
print(f"Estimated pixel resolution:   {width_meters:.2f}m x {heigth_meters:.2f}m")
print(f"Area per pixel:               {area_pixel_m2:.2f} m²")
print(f"Number of burned pixels:      {total_burned_pixels:,}")
print(f"Total burned area (m²):       {total_area_m2:,.2f} m²")
print(f"Total burned area (ha):       {total_area_ha:.2f} ha")
print("-" * 45)


predicted_mask = (ordered_severity_map == fire_cluster)

if fire_name in["pont-vilomara-2022", "ribera-2019", "artesa-2022"]:

    # Now, it is time to compare with the real one, loaded with the vectorial file
    gdf_fires = gpd.read_file("../database/" + fire_name + "/incendis.shp")

    # What is called real fire is obtained via PCA (Principal Component Analysis) and NDVI (Normalized Difference Vegetation Index)
    # The key MUNICIPI must be equal to the name of the town where the fire took place.
    real_fire = gdf_fires[gdf_fires['MUNICIPI'] == town_name]

    # By opening the metadata of the image, possible to make sure that the coordinate reference system is the same
    with rasterio.open("../database/" + fire_name + "/SENTINEL/B12_Pre.tiff") as src:
        transform = src.transform
        crs = src.crs

    real_fire = real_fire.to_crs(crs)

    # Generation of real binary mask by filling with 1 the pixels inside the polygon
    real_mask = rasterize(
        shapes = real_fire.geometry,
        out_shape = (height, width),
        transform = transform,
        fill = 0,
        default_value = 1,
        dtype = np.uint8
    )


    # Confusion matrix calculation
    # Convert both masks to a 1D array to compare pixel to pixel
    y_true = real_mask.ravel()
    y_pred = predicted_mask.ravel()

    fire_confusion_matrix = confusion_matrix(y_true, y_pred)

    print("Confusion Matrix:")
    print(fire_confusion_matrix)
    print("\n[TN  FP]")
    print("[FN  TP]\n")
    
    disp = ConfusionMatrixDisplay(
        confusion_matrix = fire_confusion_matrix, 
        display_labels=["Not burned", "Burned"]
    )

    disp.plot(cmap = plt.cm.Blues, values_format='d')

    plt.title("Confusion Matrix")

    plt.savefig("../results/" + fire_name + "/confusion_matrix.png", dpi = 300, bbox_inches='tight')

    # Show metrics such as precision, recall and f1-score
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["No Quemado", "Quemado"]))
else:
    print("Confussion Matrix could not be computed because there is no shapefile for this fire.")



# Now, comparison on severities

low_lim, upper_lim = 0.3, 2 #to define depending on the image

RdNBR_Kmeans = Kmeans_segmentation(RdNBR_, 0.3, 2, 5)

RdNBR_sev_classes = mapping_severity_class(RdNBR_)

analysis_comparison(RdNBR_sev_classes, RdNBR_Kmeans, fire_name)