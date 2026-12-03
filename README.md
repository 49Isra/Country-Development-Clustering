# Country Development Clustering

## Project Overview

Country Development Clustering is an unsupervised machine learning project that groups countries based on their socio-economic, demographic, health, infrastructure, and tourism indicators.

The project uses K-Means Clustering to identify countries with similar development characteristics and understand patterns across different countries.

## Business Objective

To segment countries into meaningful groups based on development indicators, helping identify similarities and differences in their development levels.

## Dataset

- Dataset: World Development Measurement
- Number of countries: 208
- Number of numerical features: 19
- Country name is used for identification and is excluded from model training.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Project Workflow

1. Exploratory Data Analysis (EDA)
2. Data Cleaning and Preprocessing
3. Country-level data preparation
4. Handling missing values
5. Feature selection and reduction
6. Log transformation of selected skewed features
7. Feature scaling using StandardScaler
8. Finding the optimal number of clusters
9. K-Means Clustering
10. Cluster analysis and visualization

## Machine Learning Algorithm

**K-Means Clustering**

K-Means is an unsupervised machine learning algorithm that groups similar data points into clusters based on their feature values.

The optimal number of clusters is explored using:

- Elbow Method (Inertia)
- Silhouette Score

PCA is used to visualize the clustered countries in a lower-dimensional space.

## Streamlit Application

The project includes an interactive Streamlit application to explore the clustering results.

The application allows users to select the number of clusters and view the resulting country segmentation and analysis.

## Project Structure

```text
Country-Development-Clustering/
│
├── 01_EDA.ipynb
├── 02_Data_Cleaning_...ipynb
├── Project Clustering Analysis.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/49Isra/Country-Development-Clustering.git
```

2. Navigate to the project folder:

```bash
cd Country-Development-Clustering
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Conclusion

This project applies unsupervised machine learning to explore country development patterns and segment countries based on multiple development indicators.

K-Means Clustering helps identify groups of countries with similar characteristics, while PCA provides a visual representation of the clustering results.

## Author

**Isra Tinmekar**

GitHub: https://github.com/49Isra

LinkedIn: https://www.linkedin.com/in/isra-tinmekar-08645233b/