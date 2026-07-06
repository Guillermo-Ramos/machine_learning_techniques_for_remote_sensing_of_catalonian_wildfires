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

from skimage import io
from skimage.morphology import binary_opening, binary_closing, disk

from sklearn.cluster import KMeans
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

from scipy import ndimage

import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform

import geopandas as gpd

from utils_final_project import NBR, dNBR, RdNBR, create_burn_mask, apply_morphology


fire_name = "pont-vilomara-2022"


town = {
    "ribera-2019": "LA TORRE DE L'ESPANYOL",
    "pont-vilomara-2022": "EL PONT DE VILOMARA I ROCAFORT",
    "artesa-2022": "ARTESA DE SEGRE",
    "pauls-2025": "PAÜLS"
}


town_name = town.get(fire_name, "Unknown")

print(town_name)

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
plt.savefig("../results/" + fire_name + "/Normalized_Burning_Rates", dpi = 300)


height, width = img_b12_post.shape[:2]

# .ravel() to convert a 2D matrix to 1D vector
# np.column_stack to create matrix (X, 4)
X = np.column_stack([
    img_b8a_pre.ravel(),
    img_b12_pre.ravel(),
    img_b8a_post.ravel(),
    img_b12_post.ravel()
])

Y = np.column_stack([
    NBR_pre.ravel(),
    NBR_post.ravel(),
    dNBR_.ravel(),
    RdNBR_.ravel()
])

print("Matrix form for PCA:", X.shape)

# Data normalizaton, by standardizing, to minimize factors like reflectancies
scaler = StandardScaler()
X_scaled = scaler.fit_transform(Y)

# PCA for the 4 principal components
pca = PCA(n_components = 4)
X_pca = pca.fit_transform(X_scaled)

# How much variance per component
for i, variance in enumerate(pca.explained_variance_ratio_):
    print(f"Principal Component {i+1} explains: {variance * 100:.2f}% of variance")


pc1 = X_pca[:, 0].reshape((height, width))
pc2 = X_pca[:, 1].reshape((height, width))
pc3 = X_pca[:, 2].reshape((height, width))
pc4 = X_pca[:, 3].reshape((height, width))


fig, axes = plt.subplots(2, 2, figsize=(12, 12))
axes[0, 0].imshow(pc1, cmap='gray')
axes[0, 0].set_title('PC 1 (Best component for fire)') # Best component for fire

axes[0, 1].imshow(pc2, cmap='RdBu')
axes[0, 1].set_title('PC 2')

axes[1, 0].imshow(pc3, cmap='RdBu')
axes[1, 0].set_title('PC 3')

axes[1, 1].imshow(pc4, cmap='RdBu')
axes[1, 1].set_title('PC 4') # Noise

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()

plt.savefig("../results/" + fire_name + "/principal_components.png", dpi = 300)

#### KMEANS ####


# Selecting the component and reshaping to a column vector
selected_filter = pc1.reshape(-1, 1)

# By defining 2 classes, one only cares about fire or no fire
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

clean_pixel = create_burn_mask(ordered_severity_map, fire_cluster, dNBR_, dnbr_threshold = dnbr_thr)


final_fire_map = apply_morphology(clean_pixel, radius_open = 8, radius_close = 1) # These values are selected after reviewing the outcome, so they might differ from fire to fire


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Selected pixels (K-means + dNBR)")
plt.imshow(clean_pixel, cmap = 'gray')

plt.subplot(1, 2, 2)
plt.title("Post-morphology final map")
plt.imshow(final_fire_map, cmap = 'gray')
plt.savefig("../results/" + fire_name + "/before_vs_after_morphology_PCA.png", dpi = 300, bbox_inches='tight')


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
    with rasterio.open("../database/" + fire_name + "/SENTINEL/B8A_Pre.tiff") as src:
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

    plt.savefig("../results/" + fire_name + "/confusion_matrix_PCA.png", dpi = 300, bbox_inches='tight')



    # Show metrics such as precision, recall and f1-score
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Not Burned", "Burned"]))
else:
    print("Confussion Matrix could not be computed because there is no shapefile for this fire.")




# Now, Support Vector Machine and Random Forest are computed


# Real shapefile only if it exists
if fire_name in ["pont-vilomara-2022", "ribera-2019", "artesa-2022"]:
    # For this case, the original bands are recovered, but also giving some context to the model about the pixels around.

    print("\n" + "="*50)
    
    bands_2d = [img_b8a_pre, img_b12_pre, img_b8a_post, img_b12_post]
    
    amplified_characteristics = []
    
    for band in bands_2d:
        amplified_characteristics.append(band.ravel())
        
        # Computing mean aroung pixel, giving context
        softened_band = ndimage.uniform_filter(band, size=3)
        amplified_characteristics.append(softened_band.ravel())
        
    # Now 8 charateristics
    X_spatial = np.column_stack(amplified_characteristics)

    # Scaling the new set of characteristics
    X_features = scaler.fit_transform(X_spatial)
    y_labels = real_mask.ravel() # official map

    # Sampling, to train on a moderate set of data
    idx_fire = np.where(y_labels == 1)[0]
    idx_background = np.where(y_labels == 0)[0]
    
    # Training on 5000 pixels for each class, trying to avoid under- and overfitting
    n_samples = min(5000, len(idx_fire)) 
    
    np.random.seed(10)
    sample_fire = np.random.choice(idx_fire, n_samples, replace=False)
    sample_background = np.random.choice(idx_background, n_samples, replace=False)
    
    idx_train = np.concatenate([sample_fire, sample_background])
    
    X_train = X_features[idx_train]
    y_train = y_labels[idx_train]

    print(f"Training model with {len(y_train)} pixels")

    # Training Random Forest
    rf_model = RandomForestClassifier(n_estimators = 100, random_state = 10, n_jobs = -1)
    rf_model.fit(X_train, y_train)
    
    # Training Support Vector Machine
    svm_model = SVC(kernel = 'rbf', C = 1.0, random_state = 10)
    svm_model.fit(X_train, y_train)
    

    y_pred_rf = rf_model.predict(X_features)
    y_pred_svm = svm_model.predict(X_features)
    
    map_rf = y_pred_rf.reshape((height, width))
    map_svm = y_pred_svm.reshape((height, width))

    print("\n" + "-"*20 + " RANDOM FOREST REPORT " + "-"*20)
    print(classification_report(y_labels, y_pred_rf, target_names=["No Quemado", "Quemado"]))
    print("Confusion Matrix RF:\n", confusion_matrix(y_labels, y_pred_rf))
    
    print("\n" + "-"*20 + " SVM REPORT " + "-"*20)
    print(classification_report(y_labels, y_pred_svm, target_names=["No Quemado", "Quemado"]))
    print("Confusion Matrix SVM:\n", confusion_matrix(y_labels, y_pred_svm))

    # Apply morphology and compute area
    
    rf_clean_map = apply_morphology(map_rf, radius_open = 3, radius_close = 1)
    svm_clean_map = apply_morphology(map_svm, radius_open = 3, radius_close = 1)

    area_rf = np.sum(rf_clean_map) * area_pixel_m2 / 10000
    area_svm = np.sum(svm_clean_map) * area_pixel_m2 / 10000
    print(f"Estimated area RF: {area_rf:.2f} ha")
    print(f"Estimated area SVM: {area_svm:.2f} ha")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(final_fire_map, cmap='inferno')
    axes[0].set_title("PCA")
    
    axes[1].imshow(rf_clean_map, cmap='inferno')
    axes[1].set_title("RF")
    
    axes[2].imshow(svm_clean_map, cmap='inferno')
    axes[2].set_title("SVM")
    
    for ax in axes: ax.axis('off')
    plt.tight_layout()
    plt.savefig("../results/" + fire_name + "/comparison_PCA_vs_RF_vs_SVM.png", dpi = 300, bbox_inches='tight')

else:
    print("Confussion Matrix could not be computed because there is no shapefile for this fire.")