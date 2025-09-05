import streamlit as st
import requests
import os

st.title("Transform a video into GIFs")

uploaded_file = st.file_uploader("Upload a video", type=["mp4"])

if uploaded_file:
    st.video(uploaded_file)
    if st.button("Transform Video"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "video/mp4")}
        response = requests.post("http://backend:8000/process/", files=files)

        if response.status_code == 200:
            st.success("GIF generated successfully!")
            gif_bytes = response.content
            st.image(gif_bytes, caption="Generated GIF")

        else:
            st.error("Failed to generate GIF.")
