!pip install -q imbalanced-learn 2>/dev/null
import os, json, zipfile, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.facecolor":"#0b1020","axes.facecolor":"#0b1020","axes.edgecolor":"#334155",
                     "text.color":"#cbd5e1","axes.labelcolor":"#cbd5e1","xtick.color":"#94a3b8",
                     "ytick.color":"#94a3b8","axes.grid":True,"grid.color":"#1e293b",
                     "figure.figsize":(9,4),"font.size":10})
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix, precision_recall_curve)
import joblib, sklearn
print("numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", sklearn.__version__)
