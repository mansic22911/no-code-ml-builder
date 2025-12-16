import pandas as pd
import joblib
import streamlit as st

def preprocess():
    df = pd.read_csv(r"dataset.csv")

    # df_converted = df.convert_dtypes()
        
    # type_mapping = {
    #     "string" : "text",
    #     "Int64" : "number",
    #     "Float64" : "number",
    #     "boolean" : "checkbox",
    #     "datetime64[ns]": "date"
    # }
    
    # spec = {"title" : "Generated App", "inputs": [], "buttons" :[{"label":"Submit"}]}
    
    # for col, dtype in df_converted.dtypes.items():
    #         # dtype_str = str(dtype)
    #         # field_type = type_mapping.get(dtype_str, "text")
    #         # spec["inputs"].append({"type":field_type, "label": col})

    #     unique_vals = df[col].dropna().unique().tolist()
    #     spec["inputs"].append({
    #         "type" : "select",
    #         "label" : col,
    #         "options" : unique_vals
    #     })
    
    # import json
    # json_file = "schema.json"
    # with open(json_file, "w") as f:
    #     json.dump(spec,f,indent = 4)

    
    import numpy as np
    data_new = df.replace('?',np.nan)
    cv = df.isnull().sum()
    

    def fillNullValues(data):
        try:
            for i in data.columns:
                if data[i].isnull().mean() > 20:
                    data.drop(columns = [i])
                elif data [i].dtype == 'object':
                    data[i].fillna(data[i].mode()[0],inplace=True)
                else:
                    theRange = data [i].max() - data[i].min()
                    if theRange > 200:
                        data[i].fillna (data[i].mean(), inplace = True)
                    else: 
                        data[i].fillna (data[i].median(),inplace = True)
            return{
                "message" : "null values filled successfully"
            }
        except Exception as e:
            return {
                "message" : f"Error; {e}"
            }

    fillNullValues (df)
    
    colname = []
    for x in df.columns:
        if df[x].dtypes =='object':
            colname.append(x)

    colname

    from sklearn.preprocessing import LabelEncoder

    if "encoders" not in st.session_state:
        st.session_state.encoders = {}
        for x in colname:
            le = LabelEncoder()
            df[x] = le.fit_transform(df[x])
            st.session_state.encoders[x] = le
            le_name_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
            print('Feature', x)
            print('mapping', le_name_mapping)
        st.write("Encoders created and stored in session_state!")
    else:
        # use stored encoders to transform
        for x in colname:
            le = st.session_state.encoders[x]
            df[x] = le.transform(df[x])
        st.write("Encoders loaded from session_state!")

    
     
    
    return df
                
