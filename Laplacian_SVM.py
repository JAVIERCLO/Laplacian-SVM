import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.semi_supervised import LabelSpreading
from sklearn.datasets import make_moons
from sklearn.metrics import zero_one_loss

# =========================
# Dataset
# =========================
np.random.seed(2)

X, y = make_moons(n_samples=200, noise=0.3)

# convertir a {-1,1}
y = np.where(y == 0, -1, 1)

# =========================
# Selección controlada de etiquetas
# =========================

# tomar 10 de cada clase
idx_neg = np.where(y == -1)[0][:10]
idx_pos = np.where(y == 1)[0][:10]

labeled_idx = np.concatenate([idx_neg, idx_pos])

# crear vector semi-supervisado
y_semi = np.full_like(y, -1)
y_semi[labeled_idx] = y[labeled_idx]

print("Clases en labeled:", np.unique(y_semi[labeled_idx]))

# =========================
# SVM supervisado
# =========================

svm_model = svm.SVC(kernel='rbf', gamma=2)
svm_model.fit(X[labeled_idx], y[labeled_idx])  

# =========================
# Laplacian SVM
# =========================

y_ls = np.where(y_semi == -1, -1, (y_semi == 1).astype(int))

lap_model = LabelSpreading(kernel='rbf', gamma=8)
lap_model.fit(X, y_ls)

# =========================
# Predicciones
# =========================

pred_svm = svm_model.predict(X)

pred_lap = lap_model.transduction_
pred_lap = np.where(pred_lap == 0, -1, 1)

# =========================
# Comparación de modelos (menor loss es mejor)
# =========================

loss_svm = zero_one_loss(y, pred_svm)
loss_lap = zero_one_loss(y, pred_lap)

print("Loss SVM:", loss_svm)
print("Loss Laplacian:", loss_lap)

# =========================
# Visualización
# =========================

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(X[:,0], X[:,1], c=pred_svm, cmap='bwr', s=20)
plt.scatter(X[labeled_idx,0], X[labeled_idx,1],
            facecolors='none', edgecolors='k', s=80)
plt.title("SVM")

plt.subplot(1,2,2)
plt.scatter(X[:,0], X[:,1], c=pred_lap, cmap='bwr', s=20)
plt.scatter(X[labeled_idx,0], X[labeled_idx,1],
            facecolors='none', edgecolors='k', s=80)
plt.title("Laplacian")

plt.show()