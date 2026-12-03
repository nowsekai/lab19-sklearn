import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.neighbors import KNeighborsClassifier

# Настройка шрифта для корректного отображения кириллицы на графиках
matplotlib.rcParams["font.family"] = "DejaVu Sans"

# === Задание 1. Проверка версии scikit-learn ===
print("=== Задание 1: проверка библиотеки ===")
print("Версия scikit-learn:", sklearn.__version__)

# === Задание 2. Данные и деление на train/test ===
print("\n=== Задание 2: разделение данных на train и test ===")
np.random.seed(42)                      # чтобы результат был одинаковым
hours = np.random.uniform(0, 12, 30)    # 30 студентов, от 0 до 12 часов
grade = 40 + 5 * hours + np.random.normal(0, 5, 30)

X = hours.reshape(-1, 1)                # X — таблица: 30 строк, 1 столбец
y = grade                               # y — один столбец ответов

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("Обучающая выборка:", X_train.shape)
print("Тестовая выборка:", X_test.shape)

# === Задание 3. Обучение линейной регрессии ===
print("\n=== Задание 3: обучение линейной регрессии ===")
model = LinearRegression()
model.fit(X_train, y_train)

print("Наклон (k):", round(model.coef_[0], 2))
print("Свободный член (b):", round(model.intercept_, 2))

# === Задание 4. Предсказание для новых данных ===
print("\n=== Задание 4: предсказание ===")
y_pred = model.predict(X_test)
print("Предсказания:", np.round(y_pred[:3], 1))
print("Реальные:     ", np.round(y_test[:3], 1))

new_hours = np.array([[6.0]])           # новый студент: 6 часов
print("За 6 часов модель обещает:", round(model.predict(new_hours)[0], 1))

# === Задание 5. Оценка качества — MAE ===
print("\n=== Задание 5: оценка качества (MAE) ===")
mae = mean_absolute_error(y_test, y_pred)
print("MAE:", round(mae, 2))
print("Модель ошибается в среднем на", round(mae, 1), "балла")

# Ответ на вопрос из задания:
# При 100-балльной шкале средняя ошибка (MAE) около 4 баллов — это хороший результат
# (погрешность ~4%). При 5-балльной шкале ошибка в 4 балла была бы критической
# (80% всей шкалы), делая модель непригодной.

# === Задание 6. kNN: купит ли пользователь подписку ===
print("\n=== Задание 6: классификация kNN ===")
np.random.seed(42)
n = 30
age = np.random.randint(14, 60, n)
minutes = np.random.randint(10, 400, n)
buy = ((age < 35) & (minutes > 120)).astype(int)
flip = np.random.choice(n, 3, replace=False)
buy[flip] = 1 - buy[flip]               # шум: 3 «исключения из правила»

df = pd.DataFrame({"age": age, "minutes": minutes, "bought": buy})
print("Баланс классов:", df["bought"].value_counts().to_dict())

Xk = df[["age", "minutes"]]             # два признака
yk = df["bought"]                       # метка
Xk_train, Xk_test, yk_train, yk_test = train_test_split(
    Xk, yk, test_size=0.3, random_state=42, stratify=yk
)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(Xk_train, yk_train)
pred = knn.predict(Xk_test)
print("Accuracy kNN (k=3):", round(accuracy_score(yk_test, pred), 2))

# Проверка влияния числа соседей (n_neighbors):
for k in (1, 3, 5):
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(Xk_train, yk_train)
    acc_temp = accuracy_score(yk_test, knn_temp.predict(Xk_test))
    print(f"Точность при n_neighbors={k}: {round(acc_temp, 2)}")

# Наблюдение: при n_neighbors=1 модель сильнее реагирует на шумные выбросы,
# при увеличении до 3 и 5 граница решений становится более устойчивой.

new_user = pd.DataFrame({"age": (25,), "minutes": (300,)})
print("Новый пользователь 25 лет, 300 минут -> купит?",
      knn.predict(new_user)[0])

# === Задание 7. График регрессии ===
print("\n=== Задание 7: построение графика ===")
os.makedirs("images", exist_ok=True)

plt.figure(figsize=(7, 4))
plt.scatter(X_train[:, 0], y_train, label="Обучающие данные")
plt.scatter(X_test[:, 0], y_test, color="red", label="Тестовые данные")
xs = np.linspace(0, 12, 100)
plt.plot(xs, model.intercept_ + model.coef_[0] * xs,
         "g-", label="Линия регрессии")
plt.xlabel("Часы подготовки")
plt.ylabel("Оценка")
plt.title("Линейная регрессия: часы -> оценка")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("images/regression.png", dpi=150, bbox_inches="tight")
print("График сохранён в images/regression.png")
