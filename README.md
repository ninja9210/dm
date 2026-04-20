# Data Mining Practicals
### 1. Calculate Mean and Standard Deviation
This script calculates statistical measures such as mean, standard deviation, mode, and median from a given list of data.
```python
import numpy as np
from scipy import stats

data = [1, 2, 3, 4, 5, 5, 6, 7]
mean = np.mean(data)
std_dev = np.std(data)
mode = stats.mode(data)
median = np.median(data)

print("Mean is:", mean)
print("Mode is:", mode)
print("std_dev is:", std_dev)
print("median is:", median)

```
### 2. Read the csv file
This script uses Pandas to read a CSV file named "student-data.csv" and displays basic insights like the head, tail, summary statistics, and info.
```python
import pandas as pd

df = pd.read_csv("student-data.csv")
print(df)
print(df.head())
print(df.tail())
print(df.describe())
print(df.info())

```
### 3. Calculate Aggregate function and filteration
This code creates a DataFrame of employees, filters them by department and salary, and calculates aggregate statistics for their age and salary.
```python
import pandas as pd

data = {
    "Name": ["sham", "Ram", "Sita", "Radha", "Gita"],
    "Age": [70, 19, 20, 40, 50],
    "Salary": [10000, 20000, 30000, 40000, 50000],
    "Department": ["HR", "finance", "HR", "HR", "HR"],
    "city": ["Pune", "Mumbai", "Nashik", "Shirpur", "Dhule"] 
}

df = pd.DataFrame(data)
print(df)

Hr_emp = df[df["Department"] == 'HR']
fin_emp = df[df["Department"] == 'finance']
high_salary = df[df["Salary"] > 70000]
low_salary = df[df["Salary"] < 30000]

print("HR Employee Records:", Hr_emp)
print("Finance Employee Records:", fin_emp)
print("High salary Employee Records:", high_salary)
print("Low salary Employee Records:", low_salary)

agg_stats = {
    'Age Mean': df['Age'].mean(),
    'Age sum': df['Age'].sum(),
    'Age count': df['Age'].count(),
    'Age median': df['Age'].median(),
    'Age min': df['Age'].min(),
    'Age max': df['Age'].max(),
    'salary Mean': df['Salary'].mean(),
    'salary sum': df['Salary'].sum(),
    'salary count': df['Salary'].count(),
    'salary median': df['Salary'].median(),
    'salary min': df['Salary'].min(),
    'salary max': df['Salary'].max(),
}

for key, value in agg_stats.items():
    print(f"{key}:{value}")

```
### 4. Calculate monthly sales
This script calculates total, maximum, minimum, and mean sales from a monthly dataset, and filters for months with sales greater than 8000.
```python
import pandas as pd
import matplotlib.pyplot as plt

data = {
    "Month": ["jan", "feb", "march", "apr", "may", "june", "july", "aug", "sep", "oct", "nov", "dec"],
    "Sales": [7000, 5000, 4000, 1089, 6125, 8000, 9000, 8899, 1569, 3000, 5897, 7124]
}

df = pd.DataFrame(data)
total_sales = df["Sales"].sum()
max_raw = df.loc[df["Sales"].idxmax()]
min_raw = df.loc[df["Sales"].idxmin()]
mean_sales = df["Sales"].mean()

print("Monthly sales for 2020")
print(df)

print("\n Summary")
print("Total Sales in 2026:", total_sales)
print("Highest sales", max_raw['Month'], "with", max_raw['Sales'])
print("Mean Sales", mean_sales)

filtered_df = df[df["Sales"] > 8000]
print("\n Months with sales>8000")
print(filtered_df)

```
### 5. KMeans clustering
This code scales the given features and performs KMeans clustering with 3 clusters, plots the results, and calculates the silhouette score.
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings('ignore')

data = {
    "Data mining": [7, 8, 6, 7, 8, 9, 10, 22, 33, 55, 5, 10, 11, 7],
    "Machine Learning": [33, 22, 44, 5, 6, 7, 6, 5, 9, 7, 8, 55, 77, 88],
    "Deep Learning": [7, 66, 77, 33, 55, 9, 8, 7, 6, 7, 8, 9, 99, 11]
}

df = pd.DataFrame(data)
scaler = StandardScaler()
scaler_data = scaler.fit_transform(df)

k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(scaler_data)
df["cluster"] = kmeans.labels_

plt.figure(figsize=(8,6))
plt.scatter(scaler_data[:,0], scaler_data[:,1], c=kmeans.labels_, cmap='viridis', s=50)
plt.title("KMeans clustering")
plt.xlabel("PCA component 1")
plt.ylabel("PCA component 2")
plt.colorbar(label="cluster")
plt.show()

silhouette_avg = silhouette_score(scaler_data, kmeans.labels_)
print("silhouette score", silhouette_avg)
print(df)

```
### 6. Random forest classifier
This script applies a Random Forest Classifier to "Pass-Fail Data.csv" to predict a target, outputs model accuracy, and shows the classification report.
```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv("Pass-Fail Data.csv")
df.columns = df.columns.str.strip()
df = pd.get_dummies(df, drop_first=True)

x = df.drop("pass", axis=1)
y = df["study_hours_per_week"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(x_train, y_train)

y_pred = clf.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy*100:.2f}%")
print("\n Classification report:")
print(classification_report(y_test, y_pred))

```
### 7. Linear Regression
This code snippet fits a simple linear regression model to small training data, calculates the mean squared error and R-squared values, and visualizes the regression line.
```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

data = {
    'x': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'y': [1.2, 2.2, 2.9, 3.4, 4.5, 5.1, 5.8, 5.9, 8.0, 9.1]
}

df = pd.DataFrame(data)
x = df[['x']]
y = df[['y']]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean square error=", mse)
print("R_squared=", r2)

plt.scatter(x_train, y_train, color="blue", label="Training Data")
plt.scatter(x_test, y_test, color="green", label="Test Data")
plt.plot(x_test, y_pred, color="red", label="Regression Line")
plt.title("Linear Regression")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()

```
### 8. Association Rule mining using Apriori Algorithm
This practical extracts frequent itemsets using the Apriori algorithm and generates association rules, visualizing the rules in a directed network graph.
```python
import pandas as pd
import numpy as np
import networkx as nx
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

data = {
    'Milk': [1, 0, 1, 1, 0, 1],
    'Bread': [1, 1, 1, 0, 1, 1],
    'Butter': [0, 1, 1, 1, 1, 0],
    'Eggs': [1, 0, 0, 1, 0, 1],
    'Cheese': [0, 1, 0, 1, 1, 1],
    'Cereal': [1, 0, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

frequent_itemsets = apriori(df, min_support=0.4, use_colnames=True)
print("\nFrequent Itemsets")
print(frequent_itemsets)

rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
print("\nAssociation rules")
print(rules)

G = nx.DiGraph()

def draw_graph(rules):
    for i, row in rules.iterrows():
        for antecedent in row['antecedents']:
            for consequent in row['consequents']:
                G.add_edge(antecedent, consequent, weight=row["lift"])

draw_graph(rules)

plt.figure(figsize=(8,6))
pos = nx.spring_layout(G, k=0.5)
edges = G.edges(data=True)

nx.draw(G, pos,
        with_labels=True,
        node_size=3000,
        node_color='lightblue',
        edge_color='grey'
        )

labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in edges}
nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)

plt.title("Association Rule network")
plt.show()

```
### 9. Visualize the result of clustering and compare
This code generates synthetic blob data, performs KMeans clustering, calculates the Adjusted Rand Index, and plots predicted vs. true labels for comparison.
```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

X, y = make_blobs(n_samples=300, centers=3, random_state=42)

kmeans = KMeans(n_clusters=3)
kmeans.fit(X)

labels = kmeans.labels_
centroids = kmeans.cluster_centers_
ari = adjusted_rand_score(y, labels)

print("Adjusted Rand Index (ARI) between true labels and predicted clusters:", ari)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', s=50)
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', c='red', s=200, label='Centroids')
plt.title('KMeans Clustering (Predicted Labels)')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', marker='o', s=50)
plt.title('True Labels')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.tight_layout()
plt.show()

```
### 10. Visualize the correlation matrix using a pseudocolor plot
This script generates random data to calculate and display a correlation matrix heatmap using Seaborn.
```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = np.random.rand(10, 5)
df = pd.DataFrame(data, columns=[f'Feature {i+1}' for i in range(5)])
corr_matrix = df.corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix Heatmap')
plt.show()

```
### 11. Degree Distribution network
This section charts the degree distributions of both an Erdos-Renyi graph and a Barabasi-Albert graph using NetworkX.
```python
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

G = nx.erdos_renyi_graph(n=100, p=0.05)
degrees = [G.degree(n) for n in G.nodes()]
degree_count = np.bincount(degrees)

plt.figure(figsize=(8,6))
plt.bar(range(len(degree_count)), degree_count, width=0.8, color='b', alpha=0.7)
plt.xlabel('Degree')
plt.ylabel('Frequency')
plt.title('Degree Distribution of the Network')
plt.show()

G = nx.barabasi_albert_graph(n=100, m=2)
degrees = [G.degree(n) for n in G.nodes()]
degree_count = np.bincount(degrees)

plt.figure(figsize=(8,6))
plt.bar(range(len(degree_count)), degree_count, width=0.8, color='r', alpha=0.7)
plt.xlabel('Degree')
plt.ylabel('Frequency')
plt.title('Degree Distribution of Barabási-Albert Network')
plt.show()

```
### 12. Graph visualization of network
This final block visualizes an Erdos-Renyi network while calculating and color-coding its nodes based on their degree percentiles (minimum, maximum, median, and quartiles).
```python
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

G = nx.erdos_renyi_graph(n=100, p=0.05)
degrees = [G.degree(n) for n in G.nodes()]

degree_min = np.min(degrees)
degree_max = np.max(degrees)
degree_median = np.median(degrees)
degree_q1 = np.percentile(degrees, 25)
degree_q3 = np.percentile(degrees, 75)

print(f"Minimum degree: {degree_min}")
print(f"Maximum degree: {degree_max}")
print(f"Median degree: {degree_median}")
print(f"First Quartile (Q1): {degree_q1}")
print(f"Third Quartile (Q3): {degree_q3}")

node_colors = []
for node in G.nodes():
    degree = G.degree(node)
    if degree == degree_min:
        node_colors.append('blue')
    elif degree == degree_max:
        node_colors.append('red')
    elif degree == degree_median:
        node_colors.append('green')
    elif degree <= degree_q1:
        node_colors.append('purple')
    elif degree >= degree_q3:
        node_colors.append('orange')
    else:
        node_colors.append('gray')

plt.figure(figsize=(10,8))
pos = nx.spring_layout(G)
nx.draw(G, pos, node_size=50, node_color=node_colors, with_labels=False, edge_color='lightgray')

plt.title('Network Visualization Based on Degree Statistics')
plt.show()

```
