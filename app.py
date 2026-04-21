# app.py
import os
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from predict import predict_from_path   # ✅ updated import

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return "No file uploaded"
    
    file = request.files['file']
    if file.filename == '':
        return "No file selected"
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # ✅ updated to match new function
    cls, conf, probs = predict_from_path(filepath)
    
    return render_template(
        'result.html',
        prediction=cls,
        confidence=conf,
        probs=probs,
        img_path=filepath
    )

if __name__ == '__main__':
    app.run(debug=True)
