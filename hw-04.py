from sklearn.datasets import load_breast_cancer
import pandas as pd

from sklearn.preprocessing import StandardScaler

import seaborn as sns
import matplotlib.pyplot as plt

from scipy.spatial.distance import cdist
import numpy as np


# 1. Завантаження даних
data = load_breast_cancer()

# Перегляд опису
print(data.DESCR[:500])  # виводимо частину опису, щоб не перевантажувати


# 2. Створення DataFrame з ознак
df = pd.DataFrame(data.data, columns=data.feature_names)

# Додаємо стовпець з мітками класів
df['target'] = data.target

df.head()


# 3. Виведення інформації про DataFrame
df.info()


# 4. Виведення описових статистик
df.describe()


# 5. Стандартизуємо дані
# Ініціалізація стандартизатора
scaler = StandardScaler()

# Стандартизуємо лише ознаки (без target)
X_scaled = scaler.fit_transform(df.drop(columns=['target']))

# Перетворюємо назад у DataFrame для зручності
df_scaled = pd.DataFrame(X_scaled, columns=data.feature_names)

df_scaled.head()


# 6. Варіант побудови Pairplot для лише кількох ключових ознак
# Наприклад, візьмемо найінформативніші:
#   mean radius
#   mean texture
#   mean perimeter
#   mean area

selected_features = [
    'mean radius', 
    'mean texture', 
    'mean perimeter', 
    'mean area',
    'target'
]

sns.pairplot(df[selected_features], hue='target', diag_kind='kde')
plt.show()


# 7.1. Euclidean distance (Евклідова)
dist_euclidean = cdist(df_scaled, df_scaled, metric='euclidean')
# dist_euclidean[:5, :5]

# 7.2. Manhattan distance (Манхеттенська)
# (вона ж cityblock, вона ж l1)
dist_manhattan = cdist(df_scaled, df_scaled, metric='cityblock')
# або metric='manhattan'
# або metric='l1'
# dist_manhattan[:5, :5]

# 7.3. Cosine distance (косинусна відстань)
dist_cosine = cdist(df_scaled, df_scaled, metric='cosine')
# dist_cosine[:5, :5]

# 7.4. L1 distance (синонім Manhattan)
# ала Manhattan (через Minkowski p=1)
dist_manhattan2 = cdist(df_scaled, df_scaled, metric='minkowski', p=1)
# dist_l1[:5, :5]

# 7.6. Cityblock distance
dist_cityblock = cdist(df_scaled, df_scaled, metric='cityblock')
# dist_cityblock[:5, :5]


# 8. Візуалізація через функцію heatmap з бібліотеки seaborn  
plt.figure(figsize=(10, 8))
sns.heatmap(dist_manhattan, cmap='magma')
plt.title("Manhattan (Cityblock) Distance Matrix")
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(dist_cosine, cmap='coolwarm')
plt.title("Cosine Distance Matrix")
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(dist_euclidean, cmap='viridis')
plt.title("Euclidean Distance Matrix")
plt.show()

