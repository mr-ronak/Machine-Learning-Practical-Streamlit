import streamlit as st
import requests
import pandas as pd

st.title("🌐 Read API")

url = st.text_input("Enter API URL")

if st.button("Fetch Data"):

    if url.strip() == "":
        st.warning("Please enter an API URL.")
    else:
        try:
            response = requests.get(url)

            if response.status_code == 200:

                data = response.json()

                st.success("API Loaded Successfully!")

                st.subheader("JSON Response")
                st.json(data)

                if isinstance(data, list):
                    st.subheader("Table View")
                    st.dataframe(pd.DataFrame(data))

            else:
                st.error(f"Status Code: {response.status_code}")

        except Exception as e:
            st.error(e)