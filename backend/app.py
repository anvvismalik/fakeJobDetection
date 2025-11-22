# app.py
# Flask API for Fake Job Detection

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Load the trained model (balanced version recommended)
try:
    with open('fake_job_model_balanced.pkl', 'rb') as f:
        model_data = pickle.load(f)
        model = model_data['model']
        vectorizer = model_data['vectorizer']
    print("Balanced model loaded successfully!")
    print("This model uses class_weight='balanced' to handle imbalanced data")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Make sure to train the model first with class_weight='balanced'")
    model = None
    vectorizer = None

# Initialize text processing tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def clean_text(text):
    """Clean and preprocess text data"""
    if not text or text.strip() == "":
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Tokenize and lemmatize
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens 
              if word not in stop_words and len(word) > 2]
    
    return ' '.join(tokens)


def extract_red_flags(text):
    """Identify potential red flags in job posting"""
    text_lower = text.lower()
    red_flags = []
    
    # Check for suspicious keywords
    suspicious_phrases = [
        ('payment required', 'Requests upfront payment'),
        ('registration fee', 'Requires registration fee'),
        ('wire transfer', 'Mentions wire transfers'),
        ('guaranteed income', 'Promises guaranteed income'),
        ('act now', 'Uses urgency tactics'),
        ('limited time', 'Creates false urgency'),
        ('no experience', 'No experience required for high pay'),
        ('work from home', 'Work from home with high pay promise'),
        ('personal information', 'Requests excessive personal info'),
        ('ssn', 'Asks for social security number'),
        ('bank account', 'Requests bank account details'),
    ]
    
    for phrase, flag in suspicious_phrases:
        if phrase in text_lower:
            red_flags.append(flag)
    
    # Check for excessive caps
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    if caps_ratio > 0.1:
        red_flags.append('Excessive use of capital letters')
    
    # Check for excessive exclamation marks
    exclamation_count = text.count('!')
    if exclamation_count > 3:
        red_flags.append('Excessive exclamation marks')
    
    return red_flags


def extract_positive_indicators(text):
    """Identify positive indicators in job posting"""
    text_lower = text.lower()
    indicators = []
    
    positive_phrases = [
        ('www.', 'Contains company website'),
        ('http', 'Contains company website'),
        ('benefits', 'Lists employee benefits'),
        ('salary', 'Provides salary information'),
        ('responsibilities', 'Clear job responsibilities'),
        ('qualifications', 'Specific qualifications listed'),
        ('apply through', 'Professional application process'),
        ('equal opportunity', 'Equal opportunity employer'),
        ('bachelor', 'Education requirements specified'),
        ('years of experience', 'Experience requirements clear'),
    ]
    
    for phrase, indicator in positive_phrases:
        if phrase in text_lower:
            indicators.append(indicator)
    
    return indicators


@app.route('/')
def home():
    """Home endpoint"""
    return jsonify({
        "message": "Fake Job Detector API",
        "version": "1.0",
        "endpoints": {
            "/predict": "POST - Predict if a job posting is fake",
            "/health": "GET - Check API health"
        }
    })


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Predict if a job posting is fake"""
    try:
        # Get job description from request
        data = request.get_json()
        
        if not data or 'job_description' not in data:
            return jsonify({
                "error": "Missing 'job_description' in request body"
            }), 400
        
        job_description = data['job_description']
        
        if not job_description or job_description.strip() == "":
            return jsonify({
                "error": "Job description cannot be empty"
            }), 400
        
        if model is None or vectorizer is None:
            return jsonify({
                "error": "Model not loaded. Please train and load the model first."
            }), 500
        
        # Clean and preprocess text
        cleaned_text = clean_text(job_description)
        
        if not cleaned_text:
            return jsonify({
                "error": "Job description contains no valid text after preprocessing"
            }), 400
        
        # Vectorize text
        text_vectorized = vectorizer.transform([cleaned_text])
        
        # Make prediction
        prediction = model.predict(text_vectorized)[0]
        probability = model.predict_proba(text_vectorized)[0]
        
        # Get confidence score
        confidence = float(probability[1])  # Probability of being fake
        
        # Determine result
        is_fake = prediction == 1
        result = "fake" if is_fake else "legitimate"
        
        # Extract flags and indicators
        red_flags = extract_red_flags(job_description) if is_fake else []
        positive_indicators = extract_positive_indicators(job_description) if not is_fake else []
        
        # Prepare response
        response = {
            "prediction": result,
            "confidence": confidence,
            "is_fake": bool(is_fake),
            "probability_fake": float(probability[1]),
            "probability_legitimate": float(probability[0]),
            "red_flags": red_flags if is_fake else [],
            "positive_indicators": positive_indicators if not is_fake else [],
            "warning": "This is a prediction based on machine learning. Always verify job postings independently." if is_fake else None
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            "error": f"Error processing request: {str(e)}"
        }), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Predict multiple job postings at once"""
    try:
        data = request.get_json()
        
        if not data or 'job_descriptions' not in data:
            return jsonify({
                "error": "Missing 'job_descriptions' array in request body"
            }), 400
        
        job_descriptions = data['job_descriptions']
        
        if not isinstance(job_descriptions, list):
            return jsonify({
                "error": "'job_descriptions' must be an array"
            }), 400
        
        if model is None or vectorizer is None:
            return jsonify({
                "error": "Model not loaded"
            }), 500
        
        results = []
        
        for idx, job_desc in enumerate(job_descriptions):
            try:
                cleaned_text = clean_text(job_desc)
                if not cleaned_text:
                    results.append({
                        "index": idx,
                        "error": "No valid text after preprocessing"
                    })
                    continue
                
                text_vectorized = vectorizer.transform([cleaned_text])
                prediction = model.predict(text_vectorized)[0]
                probability = model.predict_proba(text_vectorized)[0]
                
                is_fake = prediction == 1
                
                results.append({
                    "index": idx,
                    "prediction": "fake" if is_fake else "legitimate",
                    "confidence": float(probability[1]),
                    "is_fake": bool(is_fake)
                })
            except Exception as e:
                results.append({
                    "index": idx,
                    "error": str(e)
                })
        
        return jsonify({
            "results": results,
            "total": len(job_descriptions),
            "processed": len([r for r in results if 'error' not in r])
        })
    
    except Exception as e:
        return jsonify({
            "error": f"Error processing batch request: {str(e)}"
        }), 500


if __name__ == '__main__':
    print("Starting Fake Job Detector API...")
    print("Make sure you have trained the model first!")
    print("API will be available at http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)