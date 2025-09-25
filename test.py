# import numpy as np
# from sklearn.metrics.pairwise import pairwise_distances
# import matplotlib.pyplot as plt

# # Create a random dataset of 10 points with 3 features each
# X = np.random.rand(10, 3)

# # Print the shape of the dataset
# print("Shape of the dataset (X):", X.shape)
# print("\nFirst 3 rows of the dataset:")
# print(X[:3])

# # Calculate the pairwise distances using the Euclidean metric
# # The default metric is 'euclidean'
# distance_matrix = pairwise_distances(X, metric='euclidean')

# print("\nShape of the distance matrix:", distance_matrix.shape)
# print("\nPairwise distance matrix:")
# print(distance_matrix)


# # 중복 및 자기 자신과의 거리를 제외한 고유한 거리 값들만 추출
# # np.triu_indices는 대각선 위쪽 삼각 행렬의 인덱스를 반환
# unique_distances = distance_matrix[np.triu_indices(distance_matrix.shape[0], k=1)]

# # 히스토그램을 사용하여 거리 분포 시각화
# # plt.figure(figsize=(10, 6))
# # plt.hist(unique_distances, bins=10, edgecolor='black', alpha=0.7)
# # plt.title('Distribution of Pairwise Distances (Euclidean)')
# # plt.xlabel('Distance')
# # plt.ylabel('Frequency')
# # plt.grid(axis='y', alpha=0.75)

# # 플롯 저장
# # plt.savefig('pairwise_distance_distribution.png')

# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.neighbors import NearestNeighbors
# from sklearn.datasets import make_blobs

# # 1. 샘플 데이터 생성 (클러스터 3개와 일부 노이즈 포함)
# n_samples = 300
# X, _ = make_blobs(n_samples=n_samples, centers=3, n_features=2, cluster_std=0.5, random_state=42)

# # 2. 'K' 값 설정 (DBSCAN의 min_samples 값)
# # 일반적으로 데이터셋의 차원(n_features)의 2배로 설정하거나, 4~6 사이의 값으로 설정합니다.
# k = 4

# # 3. 각 점의 K번째로 가까운 이웃과의 거리 계산
# # NearestNeighbors를 사용하여 K+1개의 이웃을 찾습니다.
# # (자기 자신 포함이므로 K번째 이웃을 찾으려면 K+1로 설정)
# neighbors = NearestNeighbors(n_neighbors=k + 1)
# neighbors_fit = neighbors.fit(X)
# distances, indices = neighbors_fit.kneighbors(X)

# # 4. K번째 이웃과의 거리 추출 및 정렬
# # distances 행의 마지막 열(K번째 이웃과의 거리)을 가져옵니다.
# k_distances = np.sort(distances[:, k], axis=0)

# # 5. K-거리 그래프 시각화
# plt.figure(figsize=(12, 8))
# plt.plot(range(n_samples), k_distances)
# plt.title(f'K-Distance Graph (K = {k})', fontsize=18)
# plt.xlabel('Points sorted by distance', fontsize=14)
# plt.ylabel(f'{k}th Nearest Neighbor Distance', fontsize=14)
# plt.grid(True)

# # '팔꿈치' 지점을 시각적으로 표시
# # 이 부분은 그래프를 보고 수동으로 찾은 값입니다.
# # 실제 구현에서는 그래프를 보고 직접 판단해야 합니다.
# elbow_point = 125  # 대략적인 팔꿈치 지점 인덱스
# elbow_distance = k_distances[elbow_point]
# plt.plot(elbow_point, elbow_distance, 'ro')  # 'ro'는 빨간색 원을 의미
# plt.annotate(f'Elbow Point: ({elbow_point}, {elbow_distance:.2f})',
#              xy=(elbow_point, elbow_distance),
#              xytext=(elbow_point + 30, elbow_distance + 0.1),
#              arrowprops=dict(facecolor='black', shrink=0.05),
#              fontsize=12)

# plt.show()

# print(f"Recommended epsilon value (at the elbow point): {elbow_distance:.4f}")


import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_blobs
from kneed import KneeLocator
from sklearn.cluster import DBSCAN

# 1. 샘플 데이터 생성
# n_samples = 300
# X, _ = make_blobs(n_samples=n_samples, centers=3, n_features=2, cluster_std=0.5, random_state=42)

X = np.random.rand(100, 3)

# 2. K-거리 계산
k = 2  # min_samples 값
neighbors = NearestNeighbors(n_neighbors=k + 1)
neighbors_fit = neighbors.fit(X)
distances, indices = neighbors_fit.kneighbors(X)
k_distances = np.sort(distances[:, k], axis=0)

# 3. Kneedle 알고리즘을 사용하여 elbow point 찾기
# 'curve'를 'convex', 'direction'을 'increasing'으로 설정하여 팔꿈치 지점을 찾도록 지정
kl = KneeLocator(x=range(len(k_distances)), y=k_distances, S=1.0, curve='convex', direction='increasing')

elbow_index = kl.knee
optimal_epsilon = kl.knee_y

# 4. K-거리 그래프와 elbow point 시각화
plt.figure(figsize=(12, 8))
plt.plot(range(len(k_distances)), k_distances)
plt.title(f'K-Distance Graph (K = {k})', fontsize=18)
plt.xlabel('Points sorted by distance', fontsize=14)
plt.ylabel(f'{k}th Nearest Neighbor Distance', fontsize=14)
plt.grid(True)
plt.axvline(x=elbow_index, color='r', linestyle='--', label=f'Optimal epsilon at index {elbow_index}')
plt.plot(elbow_index, optimal_epsilon, 'ro')
plt.legend()
plt.show()

print(f"자동으로 찾은 최적의 epsilon 값: {optimal_epsilon:.4f}")
print(f"해당 지점의 인덱스: {elbow_index}")


# optimal_epsilon = 0.57

# 4. DBSCAN 클러스터링 수행
# K-거리 그래프를 통해 얻은 epsilon과 설정한 min_samples(k) 값을 사용합니다.
dbscan = DBSCAN(eps=optimal_epsilon, min_samples=k)
clusters = dbscan.fit_predict(X)

fig = plt.figure(figsize=(12, 10))
# 3차원 서브플롯 추가
ax = fig.add_subplot(111, projection='3d')

# 클러스터별로 다른 색상으로 점 시각화
unique_labels = set(clusters)
colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]

for k_label, col in zip(unique_labels, colors):
    if k_label == -1:
        # 노이즈(-1)는 검은색으로 표시
        col = 'k'
    
    class_member_mask = (clusters == k_label)
    xy = X[class_member_mask]
    
    # 3차원 산점도 그리기
    ax.scatter(xy[:, 0], xy[:, 1], xy[:, 2], c=[col], marker='o', s=10 if k_label == -1 else 40, label=f'Cluster {k_label}')

ax.set_title('DBSCAN Clustering Result (3D)', fontsize=18)
ax.set_xlabel('Feature 1', fontsize=14)
ax.set_ylabel('Feature 2', fontsize=14)
ax.set_zlabel('Feature 3', fontsize=14)
ax.legend(title='Clusters', loc='best')
plt.show()