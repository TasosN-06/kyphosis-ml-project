import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("kyphosis.csv")
print (df.head())
print(df.info())

(sns.pairplot(df,hue='Kyphosis'))
plt.show()

#with tree
from sklearn.model_selection import train_test_split

X=df.drop('Kyphosis',axis=1)
y=df['Kyphosis']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=42)

from sklearn.tree import DecisionTreeClassifier
dtree=DecisionTreeClassifier()
dtree.fit(X_train,y_train)

prediction=dtree.predict(X_test)

from sklearn.metrics import classification_report,confusion_matrix
print(classification_report(y_test,prediction))
print(confusion_matrix(y_test,prediction))

#with RandomForest
from sklearn.ensemble import RandomForestClassifier

rfc=RandomForestClassifier()
rfc.fit(X_train,y_train)
rfc_prediction=rfc.predict(X_test)
print(classification_report(y_test,rfc_prediction))
print(confusion_matrix(y_test,rfc_prediction))

