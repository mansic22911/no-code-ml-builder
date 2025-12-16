import json
import streamlit as st
import pandas as pd
import joblib


df = pd.read_csv("dataset.csv")

model = joblib.load("model.pkl")

def classify(series: pd.Series):
    n_unique = series.nunique() #how many unique values in the column
    total = len(series) #total number of rows

    if pd.api.types.is_numeric_dtype(series):
        if n_unique < 20: 
            return {"type" : "select", "options": series.dropna().unique().tolist()}
        else:
            return{"type" : "number"}
        
    if pd.api.types.is_string_dtype(series):
        if n_unique < 30 :
            return {"type" : "select", "options": series.dropna().unique().tolist()}
        else:
            return{"type" : "text"}
    
    return{"type" : "text"} #default

def json_builder (schema = "schema.json"):
    df = pd.read_csv("dataset.csv")
    column_name = st.session_state.get('target_column', None) #retrieving variable from session
    
    df = df.drop(columns=[column_name])
    
    schema = {"title" : "Generated App", "inputs": [], "buttons":[{"label":"Submit"}]}

    for col in df.columns:
        field_info = classify(df[col])
        field_info["label"] = col
        schema["inputs"].append(field_info)

    with open("schema.json","w") as f:
        json.dump(schema,f,indent=4)

def app_builder (schema_file = "schema.json"):
    with open(schema_file,"r")as f:
        schema = json.load(f)

    st.title(schema.get("title", "Dynamic App"))
    user_inputs = {}

    for field in schema["inputs"]:
        ftype = field["type"]
        label = field["label"]
        options = field.get("options", [])

        if ftype == "text":
            if label == "Gender" or label == "gender":
                user_inputs[label] = st.selectbox(label, ["Male","Female"])
            # elif options < 20:
            #     user_inputs[label] = st.selectbox(label, options)
            else:
                user_inputs[label] = st.text_input(label)
        elif ftype == "number":
            if label == "Age" or label == "age":
                user_inputs[label] = st.number_input(label, step= 10)
            else:
                user_inputs[label] = st.number_input(label)
        elif ftype == "boolean":
            user_inputs[label] = st.checkbox(label)
        elif ftype == "date":
            user_inputs[label] = st.date_input(label)
        elif ftype == "select":
            if label == "Gender" or label == "gender":
                user_inputs[label] = st.selectbox(label, ["Male","Female"])
            elif label == "Age" or label == "age":
                user_inputs[label] = st.number_input(label, step= 10)
            else:
                user_inputs[label] = st.selectbox(label, options)
            

    for button in schema.get("buttons", []):
        if st.button(button["label"]):
            column_name = st.session_state.get('target_column', None) #retrieving variable from session
            input_df = pd.DataFrame([user_inputs])
            encoders = st.session_state.get("encoders", None)
            feature_names = st.session_state.get("feature_names", None)
            for col in input_df.columns:
                if col in encoders:  # only encode categorical
                    
                    le = encoders[col]
                    input_df[col] = le.transform(input_df[col])
            input_df = input_df.reindex(columns = feature_names, fill_value=0)
            st.write("User inputs:", input_df)

            # from sklearn.preprocessing import LabelEncoder

            # le = LabelEncoder()
            # encoders = {}

            # for x in input_df:
            #     input_df[x]=le.fit_transform(input_df[x])
            #     encoders[x] = le
            #     le_name_mapping = dict(zip(le.classes_,le.transform(le.classes_)))
            #     print('Feature', x)
            #     print('mapping', le_name_mapping)

            
            
            prediction = model.predict(input_df)

            if column_name in encoders:
                decoded_pred = encoders[column_name].inverse_transform([prediction[0]])[0]
            else:
                decoded_pred = prediction[0]

            st.success(f"Predicted {column_name}: {decoded_pred}")
            
            #st.success(f"Predicted {column_name}: {prediction[0]}")

import os

def cleanup_old_encoders():
    files_to_remove = ["encoder.pkl", "feature_names.pkl"]
    for f in files_to_remove:
        if os.path.exists(f):
            os.remove(f)
            print(f"Deleted old {f}")



            
            
