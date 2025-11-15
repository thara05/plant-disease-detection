drive link for model : https://drive.google.com/drive/folders/1pGQtHjFAFrUUya9YD-jYycNNJ1EHhDWH?usp=sharing

This project is a web-based Plant Disease Detection System built using Python, Machine Learning, and Deep Learning.
The system allows users to upload an image of a plant leaf and instantly detects whether the plant is healthy or affected by a specific disease using a trained CNN (Convolutional Neural Network) model.

The aim of this project is to support farmers and agricultural researchers by offering fast, accurate, and cost-effective disease diagnosis.

Features
Simple Login Page
User enters their name and continues to the upload page.
No authentication or database used.

Image Upload
Users can upload plant leaf images (JPG/JPEG/PNG).
Images are processed and sent to the backend for prediction.

Disease Prediction
CNN model trained on Kaggle dataset (Tomato, Potato, Bell Pepper).
Predicts whether the leaf is Healthy or Diseased and identifies the disease name.

Disease Information
Displays disease symptoms, cure, and preventive measures.
Data fetched from disease_info.py.

Try Another Image
Smooth navigation with a retry button on the result page.

 Technologies Used
Programming & Framework
Python
Flask (Backend Web Framework)
Machine Learning & Deep Learning
TensorFlow
Keras
NumPy
Image Processing
PIL (Pillow)
OpenCV (optional)
Frontend
HTML
CSS
JavaScript

 How It Works
User uploads an image through the web interface.
The image is preprocessed (resized, normalized).
The CNN model predicts the disease class.
Disease details are fetched and displayed.
User can upload another image.

Dataset
The dataset for training the model is taken from Kaggle and includes:
Tomato leaves
Potato leaves
Bell Pepper leaves
Each category contains Healthy and Diseased images.

 Model Training
The CNN model was trained using TensorFlow and Keras.
The dataset was split using train_test_split from sklearn.
The final model is saved as plant_disease_model.h5.

Installation & Running the Project
1. Clone the Repository
git clone <your-repo-url>
cd Plant-Disease-Detection

2. Install Dependencies
pip install -r requirements.txt

3. Run the Application
python app.py

4. Open in Browser
http://127.0.0.1:5000/

Future Enhancements
Cover more crop types and disease categories
Add real-time leaf detection using mobile camera
Integrate IoT sensors for large-scale monitoring
Improve model accuracy using larger datasets

 Conclusion

This project demonstrates how AI and Machine Learning can support modern agriculture.
By providing fast disease detection, this system can help reduce crop losses, improve yield, and promote smart farming.
