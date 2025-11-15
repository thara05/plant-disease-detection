from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from urllib.parse import unquote
from disease_info import disease_data

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

model = load_model('model/plant_disease_model.h5')

class_labels = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Tomato_Bacterial_spot',
    'Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy'
]

@app.route('/')
def home():
    return render_template('login.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        return redirect(url_for('upload', username=username))
    return render_template('login.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        username = request.form['username']
        return render_template('upload.html', username=username)
    return render_template('upload.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    result = class_labels[class_index]

    info = disease_data.get(result, {
        "name": "Unknown Disease",
        "symptoms": "Information not available.",
        "cure": "No cure data found.",
        "prevention": "No prevention data found."
    })

    return render_template('result.html',
                           prediction=result,
                           image_path=filepath,
                           info=info)

@app.route('/details/<path:disease>')
def disease_details(disease):
    disease = unquote(disease)
    info = disease_data.get(disease, {
        "name": "Unknown Disease",
        "symptoms": "Information not available.",
        "cure": "No cure data found.",
        "prevention": "No prevention data found."
    })
    return render_template('details.html', disease=disease, info=info)

if __name__ == '__main__':
    app.run(debug=True)
