import streamlit as st

st.title("📝 Job Application Form")

with st.form("job_form"):

    name = st.text_input("Enter Name")

    age = st.number_input("Enter Age", 18, 100)

    dob = st.date_input("Date of Birth")

    qualification = st.selectbox(
        "Qualification",
        [
            "SSC",
            "HSC",
            "Diploma",
            "BCA",
            "B.Sc",
            "B.Tech",
            "MCA",
            "M.Tech"
        ]
    )

    experience = st.radio(
        "Experience",
        ["Yes", "No"]
    )

    years = st.slider(
        "Years of Experience",
        0,
        20,
        2
    )

    designation = st.selectbox(
        "Apply For",
        [
            "Software Developer",
            "Java Developer",
            "Python Developer",
            "Web Developer",
            "Data Analyst",
            "System Administrator"
        ]
    )

    submit = st.form_submit_button("Submit")

if submit:

    st.success("Application Submitted Successfully")

    st.subheader("Submitted Details")

    st.write("**Name :**", name)
    st.write("**Age :**", age)
    st.write("**DOB :**", dob)
    st.write("**Qualification :**", qualification)
    st.write("**Experience :**", experience)
    st.write("**Years :**", years)
    st.write("**Designation :**", designation)