from itertools import count
from turtledemo.penrose import start

from sklearn.cluster import DBSCAN
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances, pairwise_distances
import pandas as pd
from findpeaks import findpeaks

def obtainEpsList(data,k):
    D = pairwise_distances(data, data)


    sorted_distances = np.sort(D, axis=1)


    kdist = sorted_distances[:, k]


    fp = findpeaks(lookahead=1, interpolate=10)
    results = fp.fit(kdist)

    N = len(results['df']['peak'])


    if N < 1:
        N = 1


    kmeans = KMeans(n_clusters=N, n_init="auto", random_state=0)
    kmeans.fit(kdist.reshape(-1, 1))
    CandidateEpsList = kmeans.cluster_centers_.flatten().tolist()
    return  CandidateEpsList


def obtainMinPts(data, esp):

    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(data, data)
    counts = np.sum(D < esp, axis=1)
    return int(np.mean(counts))



def Multi_density_DBSCAN(data,CandidateEpsList,MinPtsList):
    k = Parameter_Adaptation_of_k(data,CandidateEpsList,MinPtsList)


    clusters_list = []
    for esp in CandidateEpsList:
        MinPts = obtainMinPts(data, esp)
        db = DBSCAN(eps=esp, min_samples=MinPts)
        labels = db.fit_predict(data)
        clusters_list.append(labels)

    return clusters_list



def count_clusters(data, eps, minpts):
    labels = DBSCAN(eps=eps, min_samples=minpts).fit_predict(data)

    return len(set(labels) - {-1})


def obtainMinPtsList(data,EspList):
    MinPtsList = []
    for esp in EspList:
        MinPts = max(2, int(len(data) * 0.05))  # 5% of points
        MinPtsList.append(MinPts)

    return MinPtsList

def  Parameter_Adaptation_of_k(data,CandidateEpsList,MinPts):

    Eps = CandidateEpsList
     # MinPts = obtainMinPtsList(data)
    ClusterNum=[]
    counter=0
    for i in range(len(Eps)):
        c_i = count_clusters(data, Eps[i], MinPts[i])
        ClusterNum.append(c_i)

        if i>0 and  ClusterNum[i]== ClusterNum[i-1]:
            counter=counter+1
        else:
            counter=0
        if counter >3:
            N=ClusterNum[i]
            left=i
            right=len(Eps)-1
            while left <= right:
                mid=(left+right)//2
                c_mid = count_clusters(data, Eps[mid], MinPts[mid])
                if c_mid < N:
                    right=mid-1
                else:
                    if c_mid > N:
                        left = mid+1
                    else:
                        best_index=mid
                        k=MinPts[best_index]
                        return k

    return None


def plot_clusters(data,clusters_list):
    data_array = data.values if hasattr(data, 'values') else data
    n_layers = len(clusters_list)

    for layer_idx, labels in enumerate(clusters_list):
        unique_labels = np.unique(labels)
        colors = plt.cm.get_cmap('tab10', len(unique_labels))

        plt.figure(figsize=(6, 6))
        for label in unique_labels:
            mask = labels == label
            if label == -1:
                # noise in black
                plt.scatter(data_array[mask, 0], data_array[mask, 1], c='k', marker='x', label='Noise')
            else:
                plt.scatter(data_array[mask, 0], data_array[mask, 1], c=[colors(label)], label=f'Cluster {label}')

        plt.legend()
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(f'Multi-density DBSCAN - Layer {layer_idx + 1}')
        plt.show()

data = pd.DataFrame([
    [10, 10],
    [10.1, 9.9],
    [9.8, 10.2],
    [50, 50],
    [49.9, 50.1],
    [50.2, 49.8]
])
k_start=4
CandidateEpsList = obtainEpsList(data, k_start)
MinPtsList = obtainMinPtsList(data, CandidateEpsList)
#k = Parameter_Adaptation_of_k(data, CandidateEpsList, MinPtsList)
#clusters, noise = Multi_density_DBSCAN(data, CandidateEpsList)

clusters_list = Multi_density_DBSCAN(data, CandidateEpsList, MinPtsList)
plot_clusters(data,clusters_list)
