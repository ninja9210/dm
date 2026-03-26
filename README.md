## 🔹 1. Calculate Mean, Median, Mode & Standard Deviation

```python
import numpy as np
from scipy import stats

data = [1,2,3,4,5,5,6,7]

mean = np.mean(data)
std_dev = np.std(data)
mode = stats.mode(data, keepdims=True)
median = np.median(data)

print("Mean is:", mean)
print("Mode is:", mode)
print("Std Dev is:", std_dev)
print("Median is:", median)
```

---

## 🔹 2. Read CSV File using Pandas

```python
import pandas as pd

df = pd.read_csv("student-data.csv")

print(df)
print(df.head())
print(df.tail())
print(df.describe())
print(df.info())
```

---

## 🔹 3. Aggregate Functions & Filtering

```python
import pandas as pd

data = {
    "Name":["Sham","Ram","Sita","Radha","Gita"],
    "Age":[70,19,20,40,50],
    "Salary":[10000,20000,30000,40000,50000],
    "Department":["HR","Finance","HR","HR","HR"],
    "City":["Pune","Mumbai","Nashik","Shirpur","Dhule"]
}

df = pd.DataFrame(data)

hr_emp = df[df["Department"] == 'HR']
fin_emp = df[df["Department"] == 'Finance']

high_salary = df[df["Salary"] > 30000]
low_salary = df[df["Salary"] < 30000]

print(hr_emp)
print(fin_emp)
print(high_salary)
print(low_salary)

print("Age Mean:", df['Age'].mean())
print("Salary Mean:", df['Salary'].mean())
```

---

## 🔹 4. Monthly Sales Analysis

```python
import pandas as pd

data = {
    "Month": ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
    "Sales":[7000,5000,4000,1089,6125,8000,9000,8899,1569,3000,5897,7124]
}

df = pd.DataFrame(data)

print(df)

print("Total Sales:", df["Sales"].sum())
print("Average Sales:", df["Sales"].mean())
print("Max Sales:\n", df.loc[df["Sales"].idxmax()])
print("Min Sales:\n", df.loc[df["Sales"].idxmin()])
```

---

## 🔹 5. KMeans Clustering

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd

data = {
    "Data Mining":[7,8,6,7,8,9],
    "Machine Learning":[33,22,44,5,6,7]
}

df = pd.DataFrame(data)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

kmeans = KMeans(n_clusters=2, random_state=42)
df["Cluster"] = kmeans.fit_predict(scaled_data)

print(df)
```

---

## 🔹 6. Random Forest Classifier

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd

df = pd.read_csv("Pass-Fail Data.csv")
df = pd.get_dummies(df, drop_first=True)

X = df.drop("pass", axis=1)
y = df["pass"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
```

---

## 🔹 7. Linear Regression

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd

data = {
    'x':[1,2,3,4,5],
    'y':[1.2,2.2,2.9,3.4,4.5]
}

df = pd.DataFrame(data)

X = df[['x']]
y = df['y']

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = LinearRegression()
model.fit(X_train, y_train)

print("R2 Score:", model.score(X_test, y_test))
```

---

## 🔹 8. Apriori Algorithm (Association Rules)

```python
from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd

data = {
    'Milk':[1,0,1,1],
    'Bread':[1,1,1,0],
    'Butter':[0,1,1,1]
}

df = pd.DataFrame(data)

freq_items = apriori(df, min_support=0.5, use_colnames=True)
rules = association_rules(freq_items, metric="lift", min_threshold=1)

print(freq_items)
print(rules)
```

---

## 🔹 9. Clustering Visualization

```python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

X, _ = make_blobs(n_samples=300, centers=3)

kmeans = KMeans(n_clusters=3)
labels = kmeans.fit_predict(X)

plt.scatter(X[:,0], X[:,1], c=labels)
plt.show()
```

---

## 🔹 10. Correlation Matrix Heatmap

```python
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = np.random.rand(10,5)
df = pd.DataFrame(data)

sns.heatmap(df.corr(), annot=True)
plt.show()
```

---

## 🔹 11. Degree Distribution (Network)

```python
import networkx as nx
import matplotlib.pyplot as plt

G = nx.erdos_renyi_graph(100, 0.05)
degrees = [G.degree(n) for n in G.nodes()]

plt.hist(degrees)
plt.show()
```

---

## 🔹 12. Network Visualization

```python
import networkx as nx
import matplotlib.pyplot as plt

G = nx.erdos_renyi_graph(50, 0.1)

nx.draw(G, node_size=50)
plt.show()
```

---
