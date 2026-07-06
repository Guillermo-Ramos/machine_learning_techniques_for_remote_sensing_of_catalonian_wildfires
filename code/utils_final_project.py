import numpy as np
import matplotlib.pyplot as plot
from sklearn.cluster import KMeans
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from sklearn import metrics
from scipy.spatial.distance import cdist
from scipy.optimize import curve_fit
from skimage import io, morphology, filters, feature, measure
from skimage.morphology import binary_opening, binary_closing, disk
from scipy import ndimage
from scipy import signal


def NBR(NIRband, SWIRband):
    '''
    Calculation of the Normalized Burned Ratio (NBR)
    **input**
    1) NIRband: image in the NIR band
    2) SWIRband: image in the SWIR band
    **output**
     NBR coefficient
    '''
    NIRband = NIRband.astype(np.float32)
    SWIRband = SWIRband.astype(np.float32)
    return (NIRband - SWIRband) / (NIRband + SWIRband + 1e-10)

def dNBR(prefire,postfire):
    '''
    Calculation of the severity level
    **input**
    1) prefire: NBR of prefire image
    2) postfire: NBR of postfire image
    **output**
    '''
    return prefire-postfire


def RdNBR(dNBR, NBR_prefire):
    '''
    Calculation of the relative difference of NBR
    **input**
    1) dNBR: difference of NBR
    2) NBR_prefire: NBR of image before fire
    **output**
    '''
    return dNBR / (np.abs(NBR_prefire) + 0.001) ** 0.5


def create_burn_mask(kmeans_im, burn_cluster_idx, dnbr_im, dnbr_threshold=0.1):
    '''
    Creates a boolean mask with results from K-means and dNBR
    inputs:
    - kmeans_im: 
    - burn_cluster_idx: 
    - dnbr_im: 
    - dnbr_threshold: 
    outputs:
    - final_raw_mask: 
    '''
    # 1. Píxeles que pertenecen al clúster del Kmeans que identificaste como "quemado"
    kmeans_mask = (kmeans_im == burn_cluster_idx)
    
    # 2. Píxeles que superan el umbral físico de severidad en el dNBR
    dnbr_mask = (dnbr_im > dnbr_threshold)
    
    # 3. Logical intersection where both conditions must be met
    final_raw_mask = np.logical_and(kmeans_mask, dnbr_mask)
    
    return final_raw_mask

def apply_morphology(binary_mask, radius_open, radius_close):
    '''
    Apply an opening operation to remove isolated pixels and a closing operation to fill gaps.
    inputs:
    - binary_mask: 
    - radius_open: 
    - radius_close: 
    outoput:
    - closed: 
    '''
    # Creamos un elemento estructurante circular (disco)
    selem_open = disk(radius_open)
    selem_close = disk(radius_close)
    
    # 1. Apertura: Elimina el ruido "sal y pimienta" (píxeles aislados fuera del incendio)
    cleaned = binary_opening(binary_mask, selem_open)
    
    # 2. Cierre: Conecta parches y rellena huecos internos del incendio
    closed = binary_closing(cleaned, selem_close)
    
    return closed


def elbowmethod(im, low_lim, upper_lim, title):
    '''
    This function allows to determine the more efficient number of clusters k
    by calculating inertia (a quantification of how tightly grouped data points are)
    and plotting with respect the range of ks
    **INPUT**
        - im: 2D array of image where K-Means is applied
        - low_lim, upper_lim: lower and upper thresholds to set the range of values for the sample
        - title: str, title 
    **OUTPUT**
        - Inertia: WCSS (Within Cluster Sum of Squares) array
    '''

    # List where intertia values will be saved
    inertia = []

    # Range of values for K
    K = np.linspace(1, 10, 10).astype(int)

    # Constraining the sample for K-Means to the burned region
    mask = (im > low_lim) & (im < upper_lim)

    # Reshape the dataset
    filt_im = im[mask].reshape(-1, 1) 

    # For each k, K-Means and inertia are computed
    for k in K:
        # shuffle method: to accelerate the process by taking a random sample
        sample = shuffle(filt_im, random_state=0)[:1000] 
        # training
        kmn = KMeans(n_clusters = k, init = 'k-means++', random_state = 0).fit(sample) 
        inertia.append(kmn.inertia_)

    return inertia 

def mapping_severity_class(idx_im):
    '''
    Discretization of dNBR or RdNBR  based on USGS
    **INPUT**
        - idx_im: 2D array, dNBR or RdNBR
    **OUTPUT**
        - im_map: int 2D array (classes: 0,1,2,3,4)
    '''
    #----Discretization based on thresholds--------------
    #Levels of severity, from non-existent to high, coming from USGS guidelines
    #   0: unburned
    #   1: low unburned (100-270)
    #   2: low severity (270-440)
    #   3: moderate/low severiry (440-660)
    #   4: moderate/high severity (>= 660)
    thresholds= [100,270,440,660]
    idx_im_scale = idx_im *1000
    classes = np.zeros_like(idx_im_scale, dtype=int)

    for idx,val in enumerate(thresholds):
        classes[idx_im_scale >= val] = idx+1

    return classes

def Kmeans_segmentation(im,low_lim,upper_lim,k):
    '''
    This function applies K-Means to classify regions in different clusters
    based on the level of burn severity
    **INPUT**
        - im: 2D array, image to which we want to apply K-means
        - low_lim, upper_lim: floats, lower and upper limits of burned region
        - k: int, optimal n_cluster value
    **OUTPUT**
        - im_Kmeans: 2D array, image with regions classified in clusters 
    '''

    #First, constrain the sample to the fire area
    #new_im = im.reshape(-1,1)  # adjust the shape of data

    #First, constrain the sample to the fire area
    mask = (im>low_lim)&(im<upper_lim)
    new_im = im[mask].reshape(-1,1)  # adjust the shape of data

    #K-means training on the burned pixels
    # To accelerate the training
    mostra = shuffle(new_im, random_state=0)[:1000] 
    # K-Means training
    kmn = KMeans(n_clusters=k, init='k-means++',random_state=0).fit(mostra) 
    labels = kmn.predict(new_im) #tagging
    centroids = kmn.cluster_centers_

    #Reordering cluster labels according to centroid values
    order = np.argsort(centroids.flatten())
    # first, create a dictionary of correspondence
    new_map = {}
    for new,old in enumerate(order):
        new_map[old] = new
    labels_ordered = np.zeros_like(labels)
    # apply the dictionary of ordered values cluster by cluster
    for old_label, new_label in new_map.items():
        labels_ordered[labels == old_label] = new_label
    
    #Reconstruction of the image
    #to classify regions based on the labelling of burn severity 
    #im_Kmeans = labels_ordered.reshape(im.shape)
    im_Kmeans = np.zeros(im.shape,dtype=int)
    im_Kmeans[mask] = labels_ordered + 1 

    return im_Kmeans

def analysis_comparison(severity_map, kmeans_map,fname):
    '''
    This function has the goal to evaluate the results obtained via USGS severity mapping
    and K-Means mapping.
    ***INPUT***
        - severity_map: 2D array, classes from mapping severity class
        - kmeans_map: 2D array, classes from K-means segmentation
        - fname: str, file name referring to the fire to save the plots
    ***OUTPUT***
        - cm
    '''
    # labels names
    labels = ['Unburned/Very low', 'Low', 'Moderate-Low', 'Moderate-high','High']
    # define the clusters
    N = severity_map.max() + 1

    # adjust data to avoid array manipulation issues
    severity_map_flat = severity_map.flatten()
    kmeans_map_new = kmeans_map -1
    kmeans_map_flat = kmeans_map.flatten()

    #confusion matrix
    cm = confusion_matrix(severity_map_flat,kmeans_map_flat,labels=range(N))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plot.cm.Blues)
    plot.title('Confusion Matrix')
    plot.xlabel('K-Means')
    plot.xticks(rotation=45,ha='right')
    plot.ylabel('USGS map')
    plot.savefig('../results/'+fname+'/severity-confusion-matrix-'+fname+'.png')
    plot.show()

    #visualization of both datasets
    fig, ax = plot.subplots(1,2,figsize=(10,10))
    im0=ax[0].imshow(severity_map,cmap='RdYlGn_r')
    ax[0].axis('off')
    ax[0].set_title('Severity map')
    fig.colorbar(im0,ax=ax[0],fraction=0.05)
    im1= ax[1].imshow(kmeans_map,cmap='RdYlGn_r')
    ax[1].axis('off')
    ax[1].set_title('K-Means map')
    fig.colorbar(im1,ax=ax[1],fraction=0.05)
    plot.tight_layout(pad=3.0)
    plot.savefig('../results/'+fname+'/severity-comparison-plot-'+fname+'.png')
    plot.show()
    return cm



def segmentation(im, thrs, disk_closing, disk_opening, min_size, disk_erosion, fname):
    '''
    Function to determine the fire region using mathematical morphology.
    **INPUT DATA**
        - im: SWIR image
        - thrs: float, threshold value to binarize the image
        - disk_closing: int, radius to generate a flat  disk-shaped footprint for closing
        - disk_opening: int, radius to generate a flat  disk-shaped footprint for opening
        - min_size: int, minimum object size (in pixels) to keep after removing small objects
        - disk_erosion: rint, adius to generate a flat  disk-shaped footprint for erosion
        - fname: str, filename
    **OUTPUT DATA***
        - fire_mask : 2D boolean array, final segmented fire mask with the same shape as im
    '''

    # Binarization of the image
    b_im = im > thrs

    # Mathematical morphology
    closing_b_im = morphology.binary_closing(b_im, morphology.disk(disk_closing))
    opening_b_im = morphology.binary_opening(closing_b_im, morphology.disk(disk_opening))
    fill_b_im = ndimage.binary_fill_holes(opening_b_im)
    rmv_b_im = morphology.remove_small_objects(fill_b_im, min_size = min_size)
    m_b_im = morphology.binary_erosion(rmv_b_im, morphology.disk(disk_erosion))
    labels = measure.label(m_b_im)

    # To reinforce the classifcation between burned and non-burned
    # To get rid of smallest connected components after erosion
    if labels.max() > 0:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        biggest_label = np.argmax(sizes)
        fire_mask = labels == biggest_label
    else:
        fire_mask = m_b_im

    # Recover the original extent
    fire_mask = morphology.reconstruction(fire_mask, rmv_b_im, method = 'dilation')

    # Representation of the resulting image
    plot.imshow(fire_mask, cmap = 'gray')
    plot.axis('off')
    plot.savefig("../segmentation_plots/" + fname + ".png", dpi=150, bbox_inches = 'tight')
    plot.show()

    return fire_mask
