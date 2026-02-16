import math
import matplotlib.pyplot as plt
import os


HAND_GESTURES = [
    (7.2, 8.5), (6.8, 9.1), (8.1, 7.8), (7.5, 8.9), (6.5, 8.2),
    (7.8, 9.5), (8.3, 8.1), (7.1, 8.7), (6.9, 9.3), (7.6, 8.4),
    (8.5, 9.0), (7.3, 8.8), (6.7, 9.2), (7.9, 8.3), (8.2, 9.4),
    (7.0, 8.6), (8.4, 8.0), (6.6, 9.0), (7.7, 8.2), (8.0, 9.1),
    (7.4, 8.9), (6.8, 8.7), (8.1, 9.3), (7.2, 8.1), (7.5, 9.5),
    (8.3, 8.5), (6.9, 8.3), (7.8, 9.0), (8.0, 8.8), (7.1, 9.2),

    (17.5, 9.2), (18.3, 8.7), (16.8, 10.1), (19.1, 9.5), (17.2, 8.9),
    (18.7, 10.3), (16.5, 9.8), (19.5, 9.1), (17.9, 8.5), (18.1, 10.0),
    (16.9, 9.4), (19.2, 8.8), (17.6, 10.2), (18.5, 9.3), (16.7, 8.6),
    (19.0, 9.9), (17.3, 9.0), (18.8, 10.5), (16.6, 8.9), (19.3, 9.6),
    (17.7, 10.1), (18.2, 8.8), (16.8, 9.5), (19.4, 9.2), (17.4, 10.4),
    (18.6, 9.7), (16.9, 8.7), (19.1, 10.0), (17.8, 9.1), (18.4, 9.4),
]


class DistanceMetrics:
    @staticmethod
    def compute_l2(p1, p2):
        dx = p1[0] - p2[0]
        dy = p1[1] - p2[1]
        return math.sqrt(dx * dx + dy * dy)

    @staticmethod
    def compute_manhattan(p1, p2):
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


class KNearestNeighbors:
    def __init__(self, neighbors=5):
        self.k = neighbors
        self.training_set = []
        self.class_labels = []

    def fit(self, dataset, labels):
        self.training_set = dataset
        self.class_labels = labels

    def predict_single(self, sample):
        distances_with_labels = []

        for idx, train_sample in enumerate(self.training_set):
            dist = DistanceMetrics.compute_l2(sample, train_sample)
            distances_with_labels.append((dist, self.class_labels[idx]))

        distances_with_labels.sort(key=lambda x: x[0])

        nearest_k = distances_with_labels[:self.k]

        votes = {}
        for _, label in nearest_k:
            votes[label] = votes.get(label, 0) + 1

        predicted_class = max(votes, key=votes.get)
        return predicted_class

    def predict_batch(self, samples):
        predictions = []
        for sample in samples:
            predictions.append(self.predict_single(sample))
        return predictions


class BinaryClassificationKNN:
    def __init__(self, k_value=5):
        self.k = k_value

    def split_dataset(self, data):
        heights = [point[0] for point in data]

        sorted_heights = sorted(heights)
        mid_idx = len(sorted_heights) // 2
        split_threshold = (sorted_heights[mid_idx - 1] + sorted_heights[mid_idx]) / 2.0

        initial_assignment = []
        for point in data:
            if point[0] < split_threshold:
                initial_assignment.append(0)
            else:
                initial_assignment.append(1)

        converged = False
        iteration = 0
        max_iter = 15
        current_labels = initial_assignment[:]

        while not converged and iteration < max_iter:
            iteration += 1
            new_labels = []

            for test_idx in range(len(data)):
                test_point = data[test_idx]

                neighbor_distances = []
                for train_idx in range(len(data)):
                    if train_idx != test_idx:
                        dist = DistanceMetrics.compute_l2(test_point, data[train_idx])
                        neighbor_distances.append((dist, current_labels[train_idx]))

                neighbor_distances.sort(key=lambda x: x[0])
                k_neighbors = neighbor_distances[:self.k]

                vote_count = {}
                for _, label in k_neighbors:
                    vote_count[label] = vote_count.get(label, 0) + 1

                predicted = max(vote_count, key=vote_count.get)
                new_labels.append(predicted)

            if new_labels == current_labels:
                converged = True
            else:
                current_labels = new_labels

        return current_labels

    def validate_split(self, data, labels):
        correct = 0
        total = len(data)

        for i in range(total):
            test_sample = data[i]
            true_label = labels[i]

            train_data = data[:i] + data[i+1:]
            train_labels = labels[:i] + labels[i+1:]

            knn = KNearestNeighbors(self.k)
            knn.fit(train_data, train_labels)

            predicted = knn.predict_single(test_sample)

            if predicted == true_label:
                correct += 1

        return (correct / total) * 100.0


class KMeansClustering:
    def __init__(self, num_clusters, max_iterations=150):
        self.n_clusters = num_clusters
        self.max_iterations = max_iterations
        self.cluster_centers = []
        self.assignments = []
        self.total_inertia = 0.0

    def initialize_centers_plusplus(self, data):
        centers = []

        centers.append(data[0])

        for _ in range(1, self.n_clusters):
            distances_squared = []

            for point in data:
                min_distance = float('inf')
                for center in centers:
                    d = DistanceMetrics.compute_l2(point, center)
                    if d < min_distance:
                        min_distance = d
                distances_squared.append(min_distance ** 2)

            max_idx = distances_squared.index(max(distances_squared))
            centers.append(data[max_idx])

        return centers

    def assign_to_clusters(self, data, centers):
        assignments = []

        for point in data:
            distances = []
            for center in centers:
                distances.append(DistanceMetrics.compute_l2(point, center))

            closest_cluster = distances.index(min(distances))
            assignments.append(closest_cluster)

        return assignments

    def recalculate_centers(self, data, assignments):
        new_centers = []

        for cluster_id in range(self.n_clusters):
            cluster_members = []
            for i, assignment in enumerate(assignments):
                if assignment == cluster_id:
                    cluster_members.append(data[i])

            if len(cluster_members) > 0:
                avg_height = sum(p[0] for p in cluster_members) / len(cluster_members)
                avg_width = sum(p[1] for p in cluster_members) / len(cluster_members)
                new_centers.append((avg_height, avg_width))
            else:
                new_centers.append(self.cluster_centers[cluster_id])

        return new_centers

    def calculate_inertia(self, data, centers, assignments):
        total = 0.0
        for i, point in enumerate(data):
            center = centers[assignments[i]]
            distance = DistanceMetrics.compute_l2(point, center)
            total += distance ** 2
        return total

    def fit(self, data):
        self.cluster_centers = self.initialize_centers_plusplus(data)

        for iteration in range(self.max_iterations):
            self.assignments = self.assign_to_clusters(data, self.cluster_centers)

            new_centers = self.recalculate_centers(data, self.assignments)

            movement = sum(DistanceMetrics.compute_l2(self.cluster_centers[i], new_centers[i])
                          for i in range(self.n_clusters))

            self.cluster_centers = new_centers

            if movement < 0.0001:
                break

        self.total_inertia = self.calculate_inertia(data, self.cluster_centers, self.assignments)

        return self.assignments, self.cluster_centers, self.total_inertia


class Visualizer:
    @staticmethod
    def create_knn_plot(data, labels, output_path='.'):
        figure = plt.figure(figsize=(11, 8))
        axis = figure.add_subplot(111)

        group_0 = [(data[i][0], data[i][1]) for i in range(len(data)) if labels[i] == 0]
        group_1 = [(data[i][0], data[i][1]) for i in range(len(data)) if labels[i] == 1]

        if group_0:
            heights_0 = [p[0] for p in group_0]
            widths_0 = [p[1] for p in group_0]
            axis.scatter(heights_0, widths_0, c='crimson', marker='o',
                        s=120, label='Group 0: Fist', alpha=0.7,
                        edgecolors='darkred', linewidths=1.5)

        if group_1:
            heights_1 = [p[0] for p in group_1]
            widths_1 = [p[1] for p in group_1]
            axis.scatter(heights_1, widths_1, c='royalblue', marker='^',
                        s=120, label='Group 1: Palm', alpha=0.7,
                        edgecolors='darkblue', linewidths=1.5)

        axis.set_xlabel('Height (cm)', fontsize=13, fontweight='bold')
        axis.set_ylabel('Width (cm)', fontsize=13, fontweight='bold')
        axis.set_title('k-NN Binary Classification Results', fontsize=15, fontweight='bold')
        axis.legend(fontsize=12, loc='best')
        axis.grid(True, alpha=0.4, linestyle='--')

        filename = os.path.join(output_path, 'knn_binary_split.png')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()

        return filename

    @staticmethod
    def create_kmeans_plot(data, k_list, output_path='.'):
        num_plots = len(k_list)
        figure, axes = plt.subplots(1, num_plots, figsize=(7*num_plots, 6))

        if num_plots == 1:
            axes = [axes]

        palette = ['crimson', 'royalblue', 'forestgreen', 'darkorange', 'purple']

        for plot_idx, k_val in enumerate(k_list):
            ax = axes[plot_idx]

            clusterer = KMeansClustering(k_val)
            assignments, centers, inertia = clusterer.fit(data)

            for cluster_num in range(k_val):
                cluster_points = [data[i] for i in range(len(data)) if assignments[i] == cluster_num]

                if cluster_points:
                    h_coords = [p[0] for p in cluster_points]
                    w_coords = [p[1] for p in cluster_points]
                    ax.scatter(h_coords, w_coords,
                             c=palette[cluster_num % len(palette)],
                             s=90, alpha=0.65, edgecolors='black', linewidths=1,
                             label=f'Group {cluster_num}')

            center_heights = [c[0] for c in centers]
            center_widths = [c[1] for c in centers]
            ax.scatter(center_heights, center_widths, c='gold', marker='*',
                      s=400, edgecolors='black', linewidths=2.5,
                      label='Centers', zorder=10)

            ax.set_xlabel('Height (cm)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Width (cm)', fontsize=12, fontweight='bold')
            ax.set_title(f'k-means: clusters={k_val}\nInertia={inertia:.2f}',
                        fontsize=13, fontweight='bold')
            ax.legend(fontsize=10, loc='best')
            ax.grid(True, alpha=0.35, linestyle=':')

        filename = os.path.join(output_path, 'kmeans_clusters.png')
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()

        return filename




def execute_pipeline():
    print("\n")

    print("HAND GESTURE RECOGNITION SYSTEM")



    print("\n>> Dataset: 60 samples")
    print(">> Features: (Height, Width)")
    print(">> Task: Binary classification + Clustering analysis\n")

    save_directory = '.'

    print("PHASE 1: k-Nearest Neighbors Binary Classification")

    print("\n[1/4] Initializing classifier...")
    binary_knn = BinaryClassificationKNN(k_value=5)

    print("[2/4] Executing split algorithm...")
    class_assignments = binary_knn.split_dataset(HAND_GESTURES)

    count_class_0 = sum(1 for label in class_assignments if label == 0)
    count_class_1 = sum(1 for label in class_assignments if label == 1)

    print(f"[3/4] Classification complete:")
    print(f"       Class 0: {count_class_0} samples")
    print(f"       Class 1: {count_class_1} samples")

    subset_0 = [HAND_GESTURES[i] for i in range(len(HAND_GESTURES)) if class_assignments[i] == 0]
    subset_1 = [HAND_GESTURES[i] for i in range(len(HAND_GESTURES)) if class_assignments[i] == 1]

    if subset_0:
        mean_h0 = sum(p[0] for p in subset_0) / len(subset_0)
        mean_w0 = sum(p[1] for p in subset_0) / len(subset_0)
        print(f"\n      Class 0 statistics:")
        print(f"      Mean height: {mean_h0:.2f} cm")
        print(f"      Mean width: {mean_w0:.2f} cm")

    if subset_1:
        mean_h1 = sum(p[0] for p in subset_1) / len(subset_1)
        mean_w1 = sum(p[1] for p in subset_1) / len(subset_1)
        print(f"\n      Class 1 statistics:")
        print(f"       Mean height: {mean_h1:.2f} cm")
        print(f"       Mean width: {mean_w1:.2f} cm")

    print("\n[4/4] Running cross-validation...")
    accuracy_score = binary_knn.validate_split(HAND_GESTURES, class_assignments)
    print(f"       Leave-one-out accuracy: {accuracy_score:.1f}%")

    plot_file_knn = Visualizer.create_knn_plot(HAND_GESTURES, class_assignments, save_directory)
    print(f"\n>> Visualization saved: {plot_file_knn}\n")

    print("PHASE 2: k-means Clustering Analysis")

    cluster_configurations = [2, 3, 5]

    for k_config in cluster_configurations:
        print(f"\n{'─'*80}")
        print(f"Configuration: k = {k_config}")
        print(f"{'─'*80}")

        clusterer = KMeansClustering(k_config)
        cluster_labels, cluster_centers, total_inertia = clusterer.fit(HAND_GESTURES)

        print(f"\n  Optimization result:")
        print(f"   Total inertia: {total_inertia:.2f}")

        print(f"\n  Cluster centers:")
        for center_idx, center in enumerate(cluster_centers):
            print(f"   Center {center_idx}: H={center[0]:.2f} cm, W={center[1]:.2f} cm")

        print(f"\n  Distribution:")
        for cluster_idx in range(k_config):
            members = [HAND_GESTURES[i] for i in range(len(HAND_GESTURES))
                      if cluster_labels[i] == cluster_idx]
            size = len(members)

            if members:
                avg_height = sum(p[0] for p in members) / size
                avg_width = sum(p[1] for p in members) / size
                print(f"   Cluster {cluster_idx}: {size} samples " +
                      f"(H̄={avg_height:.2f}, W̄={avg_width:.2f})")

    plot_file_kmeans = Visualizer.create_kmeans_plot(HAND_GESTURES, cluster_configurations, save_directory)
    print(f"\n>> Visualization saved: {plot_file_kmeans}\n")




if __name__ == "__main__":
    execute_pipeline()
