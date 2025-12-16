from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
import streamlit as st

def xydata(column_name):
    df = pd.read_csv("temp.csv")
    # column_index = df.columns.get_loc(column_name)
    y = df[column_name]
    x = df.drop(columns=[column_name])
    
    if "feature_names" not in st.session_state:
        st.write(f"{x}")
        st.session_state.feature_names = x.columns.tolist()
        st.write("Feature names stored in session_state!")
        st.write(f"Feature dict: {st.session_state.feature_names}")
    # joblib.dump(feature_names, "feature_names.pkl")
    
    


    return x, y

def train_test_data(x,y):
    
       
    
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=.3,random_state=10)
    
    
    return x_train, x_test, y_train, y_test

def logistic(x_train,x_test,y_train,y_test):
    model_logistic = LogisticRegression(max_iter=13000)
    model_logistic.fit(x_train,y_train)

    y_pred =  model_logistic.predict(x_test)
    cfm = confusion_matrix(y_test,y_pred)
    acc = accuracy_score(y_test,y_pred)

    return acc, model_logistic

def knn(x_train,x_test,y_train,y_test):
    model_KNN = KNeighborsClassifier(n_neighbors=int(np.sqrt(len(x_train))), metric='euclidean')
    model_KNN.fit(x_train,y_train)

    y_pred =  model_KNN.predict(x_test)
    cfm = confusion_matrix(y_test,y_pred)
    acc = accuracy_score(y_test,y_pred)

    return acc, model_KNN

def dt(x_train,x_test,y_train,y_test):
    model_DT= DecisionTreeClassifier(criterion = 'gini',random_state=10)
    model_DT.fit(x_train,y_train)
    
    y_pred =  model_DT.predict(x_test)
    cfm = confusion_matrix(y_test,y_pred)
    acc = accuracy_score(y_test,y_pred)

    return acc, model_DT 

def rf(x_train,x_test,y_train,y_test):
    model_RandomForest =  RandomForestClassifier(n_estimators=10)
    model_RandomForest.fit(x_train,y_train)
    
    y_pred =  model_RandomForest.predict(x_test)
    cfm = confusion_matrix(y_test,y_pred)
    acc = accuracy_score(y_test,y_pred)

    return acc, model_RandomForest 

