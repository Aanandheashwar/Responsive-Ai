from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt

iris = load_iris()
x, y = iris.data, iris.target

rf = RandomForestClassifier(random_state=42)
rf.fit(x, y)

importances = pd.Series(rf.feature_importances_, index=iris.feature_names)
importances.nlargest(4).plot(kind='bar')
plt.title("Global Feature Importance (Random Forest)")
plt.show()
