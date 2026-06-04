# Titanic Passenger Segmentation Using K-Means Clustering and PCA

## Project Overview

This project demonstrates the application of unsupervised machine learning techniques on the Titanic dataset. Unlike supervised learning, unsupervised learning does not use predefined target labels. Instead, it identifies hidden patterns and relationships within the data.

The project utilizes K-Means Clustering to group passengers with similar characteristics and Principal Component Analysis (PCA) to reduce data dimensionality for easier visualization and interpretation.

The dataset used in this project was obtained after performing data cleaning and feature engineering on the Titanic dataset.

---

## Objectives

The primary objectives of this project are:

* Perform data preprocessing on the Titanic dataset.
* Apply feature scaling to normalize the data.
* Use K-Means Clustering to identify passenger groups.
* Apply Principal Component Analysis (PCA) for dimensionality reduction.
* Visualize clusters using PCA-transformed data.
* Analyze passenger segmentation patterns through unsupervised learning.

---

## Dataset Description

The Titanic dataset contains information about passengers aboard the RMS Titanic.

The dataset includes various demographic and travel-related attributes such as:

* Passenger Class (Pclass)
* Age
* Gender
* Fare
* Number of Siblings/Spouses
* Number of Parents/Children
* Embarked Port
* Family Size
* Engineered Features from Previous Preprocessing Tasks

The cleaned dataset generated in Task 2 was used as the input dataset for this project.

---

## Data Preprocessing

Before applying clustering algorithms, the dataset underwent preprocessing to ensure data quality and consistency.

### Steps Performed

#### Handling Missing Values

* Missing age values were filled using appropriate statistical methods.
* Missing embarked values were handled during preprocessing.

#### Removing Irrelevant Features

* Non-numerical columns that could not contribute directly to clustering were excluded.

#### Feature Scaling

Since clustering algorithms are distance-based, all numerical features were standardized using StandardScaler.

Feature scaling ensures that variables with larger numerical values do not dominate the clustering process.

---

## K-Means Clustering

### What is K-Means?

K-Means is one of the most popular unsupervised machine learning algorithms.

The algorithm works by:

1. Selecting a specified number of clusters (K).
2. Assigning data points to the nearest cluster center.
3. Updating cluster centroids.
4. Repeating the process until convergence.

In this project, K-Means was used to identify groups of passengers with similar characteristics.

---

## Elbow Method

To determine an appropriate number of clusters, the Elbow Method was applied.

The Within-Cluster Sum of Squares (WCSS) was calculated for multiple cluster values.

The resulting graph helps identify the optimal number of clusters by locating the "elbow point," where adding additional clusters provides diminishing returns.

### Output Generated

* elbow_method.png

---

## Principal Component Analysis (PCA)

### What is PCA?

Principal Component Analysis (PCA) is a dimensionality reduction technique.

It transforms high-dimensional data into a smaller number of principal components while preserving as much information as possible.

### Benefits of PCA

* Reduces computational complexity.
* Improves visualization.
* Helps identify hidden patterns.
* Removes redundant information.

In this project, PCA reduced the dataset to two principal components for visualization purposes.

---

## Cluster Visualization

After clustering and dimensionality reduction, passenger data was visualized in a two-dimensional space.

Each point in the graph represents a passenger.

Passengers belonging to the same cluster share similar characteristics and are displayed using the same cluster label.

### Output Generated

* pca_clusters.png

---

## Clustered Dataset

The final clustered dataset was saved after assigning cluster labels to every passenger.

This dataset can be used for further analysis and interpretation.

### Output Generated

* clustered_titanic.csv

---

## Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Scikit-Learn

### Machine Learning Techniques

* K-Means Clustering
* Principal Component Analysis (PCA)

---

## Project Structure

Task4_Titanic_Clustering_PCA

├── dataset
│   └── cleaned_titanic.csv

├── outputs
│   ├── clustered_titanic.csv
│   ├── elbow_method.png
│   └── pca_clusters.png

├── main.py

├── README.md

├── requirements.txt

└── .gitignore

---

## Results

The K-Means algorithm successfully grouped passengers into clusters based on similarities in their features.

The Elbow Method was used to analyze the optimal number of clusters.

PCA reduced the dimensionality of the dataset and enabled clear visualization of passenger segments.

The clustered dataset was generated and exported for future analysis.

---

## Conclusion

This project successfully demonstrates the application of unsupervised machine learning techniques on the Titanic dataset. K-Means Clustering was used to discover hidden groups among passengers, while PCA provided an effective method for reducing dimensionality and visualizing the resulting clusters.

The project highlights the importance of data preprocessing, feature scaling, clustering, and dimensionality reduction in exploratory data analysis and machine learning workflows.
