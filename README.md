 BoneScanner – AI-Based Bone Detection and Labeling System

 Project Overview

BoneScanner is a Python-based AI application designed to identify human skeletal landmarks and map them to corresponding anatomical structures. It uses MediaPipe landmark detection to recognize body points and provide bone-related labels for posture and skeletal visualization.

 Objectives

- Detect key human body landmarks.
- Identify and label corresponding anatomical structures.
- Visualize skeletal points and bone connections.
- Explore AI-based human posture and skeletal analysis.
- 
 Technologies Used

- **Programming Language:** Python
- **AI/ML Framework:** MediaPipe
- **Computer Vision:** OpenCV (if used in implementation)
- **Model:** MediaPipe Holistic Landmarker
- **Development Environment:** Visual Studio Code

 Project Structure

```text
filesfinal/
│
├── models/
│   └── holistic_landmarker.task
│
├── bone_labeler.py
├── requirements.txt
├── .gitignore
└── README.md

 Installation and Setup

 1. Clone the Repository


git clone https://github.com/Sasmithashree/bonescanner.git


2. Navigate to the Project Folder


cd bonescanner


3. Create a Virtual Environment


python -m venv venv

 4. Activate the Virtual Environment


venv\Scripts\activate

 5. Install Dependencies


pip install -r requirements.txt


 Run the Application

python bone_labeler.py


 Key Features

- Human body landmark detection.
- Anatomical bone identification and labeling.
- Skeletal point mapping.
- AI-assisted posture visualization.

 Future Enhancements

- Real-time webcam-based skeletal detection.
- Improved anatomical bone classification.
- Enhanced 3D skeletal visualization.
- Posture analysis and reporting.

 Developer

Sasmitha Chandrasekaran

B.Tech – Information Technology

**Project Domain:** Artificial Intelligence and Machine Learning

---

⭐ Developed as an AI/ML project exploring computer vision and human skeletal landmark detection.
