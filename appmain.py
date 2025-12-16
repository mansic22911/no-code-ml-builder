import streamlit as st
import pandas as pd
from pathlib import Path
from streamlit_keypress import key_press_events
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib
from preprocess_page import preprocess
from algorithm_application import xydata, train_test_data, logistic, knn, dt, rf
from generated_app import app_builder, classify, json_builder, cleanup_old_encoders
import json



st.set_page_config(
     page_title="No code ML Builder",
     page_icon="🧊",
     layout="wide",
     initial_sidebar_state="expanded",
     
 )

# page_bg_img = """
#     <style>
#     [data-testid="stAppViewContainer"] > .main {
#         background-color: #FFFFFF; 
#     }
#     </style>
#     """
# st.markdown(page_bg_img, unsafe_allow_html=True)



st.title("No code ML builder")


selection = st.sidebar.selectbox("options",["Step 1: Upload Data","Step 2: Preprocess your data","Step 3: Apply the best Algorithm","Step 4: Generate your streamlit app"])

def main():
    

    if selection == "Step 1: Upload Data":
    
    # uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        uploaded_file = st.file_uploader("Upload your file here", type= ["csv","sql"])

        if uploaded_file is not None:
            # Get the full filename
            file_name = uploaded_file.name

            # Extract the file extension using pathlib
            file_extension = Path(file_name).suffix
            # st.write(f"Uploaded file name: {file_name}")
            st.write(f"File extension: {file_extension}")
        

            df = pd.read_csv(uploaded_file)

                
        
        # file_path = os.path.join(save_folder, uploaded_file.name)
            if st.button("Submit") :
                       
                # save_folder = "No code ML Builder"
                # file_path = os.path.join(save_folder, uploaded_file.name)
                edited_df = st.data_editor(df, use_container_width=True, hide_index=True)
                edited_df.to_csv("dataset.csv", index=False)
                st.success("Changes saved successfully!")
                

        
    elif selection == "Step 2: Preprocess your data":
        
        st.write("Preprocess your data")  
        df = preprocess()
        st.dataframe(df)
        if st.button("Save preprocessed file") :
            edited_df = st.data_editor(df, use_container_width=True, hide_index=True)
            edited_df.to_csv("temp.csv", index=False)
            st.success("Changes saved successfully!")

    elif selection == "Step 3: Apply the best Algorithm" :
        df = pd.read_csv("temp.csv")
        st.dataframe(df)
        
        column_name = st.text_input("Enter the column name")
        st.session_state['target_column'] = column_name #variable stored in session state    
        key = key_press_events()
        try: 
            if key == 'Enter':
                
                x,y = xydata(column_name)
                x_train, x_test, y_train, y_test = train_test_data(x,y)
                st.write({x_train.shape, x_test.shape, y_train.shape, y_test.shape})

                

                acc_logistic, model_logistic = logistic(x_train,x_test,y_train,y_test)
                st.write(f"Accuracy of Logistic Regression model: {acc_logistic*100:.2f}%")

                acc_knn, model_knn = knn(x_train,x_test,y_train,y_test)
                st.write(f"Accuracy of K-nearest neighbour model: {acc_knn*100:.2f}%")

                acc_dt, model_dt = dt(x_train,x_test,y_train,y_test)
                st.write(f"Accuracy of Decision Tree model: {acc_dt*100:.2f}%")

                acc_rf, model_rf = rf(x_train,x_test,y_train,y_test)
                st.write(f"Accuracy of Random Forest Tree model: {acc_rf*100:.2f}%")

                best_acc = max (acc_logistic,acc_knn, acc_dt,acc_rf)
                st.write({best_acc})
       

                if best_acc == acc_logistic:
                    joblib.dump(model_logistic,"model.pkl")
                    st.write("Logistic")
                elif best_acc == acc_knn:
                    joblib.dump(model_knn,"model.pkl")
                    st.write("knn")
                elif best_acc == acc_dt:
                    joblib.dump(model_dt,"model.pkl")
                    st.write("dt")
                elif best_acc == acc_rf:
                    joblib.dump(model_rf,"model.pkl")
                    st.write("rf")
            
            

        except: 
            st.warning("Please write proper column name")
        

    elif selection == "Step 4: Generate your streamlit app":
        df  = pd.read_csv("dataset.csv")
        column_name = st.session_state.get('target_column', None) #retrieving variable from session
        
        for col in df.columns:
            
            if col == column_name:
                st.write("code works")
                
                continue
            st.write({col})
            series = df[col]
            
            
        
        classify(series)
        json_builder()
        app_builder()
  

if __name__ == "__main__":
    main()

