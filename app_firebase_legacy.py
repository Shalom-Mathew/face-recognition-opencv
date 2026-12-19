import streamlit as st
import cv2
import numpy as np
import base64
import firebase_admin
import os
import requests
import threading
import time
from datetime import datetime
from firebase_admin import credentials, firestore
from streamlit_webrtc import webrtc_streamer, VideoFrameCallback
import av
import pandas as pd

FIREBASE_CREDS_FILE = "firebase_creds.json"

CASCADE_FILE_NAME = "haarcascade_frontalface_default.xml"
CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"

CAPTURE_COOLDOWN = 10

COLLECTION_NAME = "captures"


@st.cache_resource
def init_firebase():
    """Initializes the Firebase Admin SDK. Stops the app if creds are missing."""
    if not os.path.exists(FIREBASE_CREDS_FILE):
        st.error(f"Firebase credentials file not found: '{FIREBASE_CREDS_FILE}'.")
        st.info("Please follow the instructions in README.md to get this file.")
        st.stop()

    if not firebase_admin._apps:
        try:
            creds = credentials.Certificate(FIREBASE_CREDS_FILE)
            firebase_admin.initialize_app(creds)
        except Exception as e:
            st.error(f"Failed to initialize Firebase: {e}")
            st.stop()
    
    return firestore.client()

@st.cache_resource
def load_cascade():
    """Downloads and loads the Haar Cascade classifier."""
    if not os.path.exists(CASCADE_FILE_NAME):
        st.info(f"Downloading {CASCADE_FILE_NAME}...")
        try:
            r = requests.get(CASCADE_URL)
            r.raise_for_status()
            with open(CASCADE_FILE_NAME, 'wb') as f:
                f.write(r.content)
        except Exception as e:
            st.error(f"Failed to download Haar Cascade file: {e}")
            st.stop()
    
    return cv2.CascadeClassifier(CASCADE_FILE_NAME)


@st.cache_data(ttl=10) 
def fetch_data(db):
    """Fetches capture data from Firestore."""
    try:
        captures_ref = db.collection(COLLECTION_NAME).order_by(
            'timestamp', direction=firestore.Query.DESCENDING
        ).stream()
        
        data = []
        for doc in captures_ref:
            doc_data = doc.to_dict()
            doc_data['id'] = doc.id
            data.append(doc_data)
        
        if not data:
            return pd.DataFrame()
            
        return pd.DataFrame(data)
    except Exception as e:
        st.error(f"Error fetching data from Firestore: {e}")
        return pd.DataFrame()

class FaceDetector(VideoFrameCallback):
    def __init__(self):
        self.face_cascade = load_cascade()
        self.db = init_firebase()
        self.last_capture_time = 0
        self.lock = threading.Lock()

    def save_capture(self, img_bgr):
        """Encodes and saves the captured frame to Firebase in a separate thread."""
        try:
            _, buffer = cv2.imencode('.jpg', img_bgr)
            
            b64_string = base64.b64encode(buffer).decode('utf-8')
            
            timestamp = datetime.now()
            
            doc_ref = self.db.collection(COLLECTION_NAME).add({
                'timestamp': timestamp,
                'image_b64': b64_string
            })
            
            print(f"Saved capture {doc_ref.id} at {timestamp}")
            
        except Exception as e:
            print(f"Error saving to Firebase: {e}")

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        face_detected = len(faces) > 0
        
        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
        current_time = time.time()
        
        with self.lock:
            if face_detected and (current_time - self.last_capture_time > CAPTURE_COOLDOWN):
                self.last_capture_time = current_time

                threading.Thread(target=self.save_capture, args=(img.copy(),)).start()


        return av.VideoFrame.from_ndarray(img, format="bgr24")

def main():
    st.set_page_config(layout="wide")
    st.title("Webcam Face Detection & Firebase Capture")
    
    try:
        db = init_firebase()
        load_cascade()
    except Exception as e:

        return

    col1, col2 = st.columns(2)


    with col1:
        st.header("Webcam Feed")
        st.info("Your webcam feed is processed locally. A snapshot is sent to Firebase ONLY when a face is detected.")
        
        webrtc_streamer(
            key="webcam",
            video_frame_callback=FaceDetector,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            media_stream_constraints={"video": True, "audio": False}
        )


    with col2:
        st.header("Captured Data from Firebase")
        
        if st.button("Refresh Data"):
            st.cache_data.clear()
            
        df = fetch_data(db)
        
        if df.empty:
            st.info("No captures found in database yet.")
        else:
            st.success(f"Total captures: {len(df)}")
            
            st.subheader("Latest Capture")
            try:
                latest_capture = df.iloc[0]
                
                if not isinstance(latest_capture['timestamp'], str):
                     st.write(f"**Timestamp:** {latest_capture['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                else:
                    st.write(f"**Timestamp:** {latest_capture['timestamp']}")

                img_data = base64.b64decode(latest_capture['image_b64'])
                st.image(img_data, caption=f"Capture ID: {latest_capture['id']}", use_column_width=True)
                
            except Exception as e:
                st.error(f"Error displaying latest image: {e}")

            st.subheader("Capture Log")
            df_display = df.drop(columns=['image_b64'])
            st.dataframe(df_display, use_container_width=True, height=400)

if __name__ == "__main__":
    main()
