from sklearn.datasets import load_breast_cancer
import pandas as pd

from sklearn.preprocessing import StandardScaler

import seaborn as sns
import matplotlib.pyplot as plt


# Завантаження даних
data = load_breast_cancer()

# Перегляд опису
print(data.DESCR[:500])  # виводимо частину опису, щоб не перевантажувати


# Створення DataFrame з ознак
df = pd.DataFrame(data.data, columns=data.feature_names)

# Додаємо стовпець з мітками класів
df['target'] = data.target

df.head()


# Виведення інформації про DataFrame
df.info()


# Виведення описових статистик
df.describe()


# Ініціалізація стандартизатора
scaler = StandardScaler()

# Стандартизуємо лише ознаки (без target)
X_scaled = scaler.fit_transform(df.drop(columns=['target']))

# Перетворюємо назад у DataFrame для зручності
df_scaled = pd.DataFrame(X_scaled, columns=data.feature_names)

df_scaled.head()


# Варіант побудови Pairplot для лише кількох ключових ознак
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
