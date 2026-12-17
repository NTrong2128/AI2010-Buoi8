"""So sánh k-NN và MLP trên bộ dữ liệu Iris (Buổi 8)."""
import warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

iris = load_iris()
X, y = iris.data, iris.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
print(f"Train: {len(X_tr)} mau | Test: {len(X_te)} mau")

mo_hinh = {
    "k-NN (k=5, chuan hoa)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "MLP (10, 10)":          make_pipeline(StandardScaler(), MLPClassifier((10, 10), max_iter=3000, random_state=1)),
}
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
for ten, m in mo_hinh.items():
    m.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, m.predict(X_te))
    cv = cross_val_score(m, X, y, cv=kf)
    print(f"\n{ten}: test acc = {acc:.3f} | CV 10 phan = {cv.mean():.3f} +/- {cv.std():.3f}")
    print(confusion_matrix(y_te, m.predict(X_te)))

print("\nChon k cho k-NN (CV 10 phan):")
for k in (1, 3, 5, 7, 11, 15, 21):
    s = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=kf).mean()
    print(f"  k={k:2d}: {s:.3f}")
