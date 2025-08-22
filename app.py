#!/usr/bin/env python3
"""
Baccarat Prediction API - Optimized Version
Fixed encoding issues, performance problems, and concurrency issues
"""

import os
import json
import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import random

# Third-party libraries
import numpy as np
import joblib
import xgboost as xgb
import lightgbm as lgb
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# CORS Configuration
CORS(app, 
     origins=[
         "https://cdpn.io",
         "https://codepen.io",
         "https://s.codepen.io",
         "http://localhost:*",
         "http://127.0.0.1:*",
         f"https://{os.environ.get('KOYEB_PUBLIC_DOMAIN', 'app')}.koyeb.app"
     ],
     methods=["GET", "POST", "DELETE", "OPTIONS"],
     allow_headers=["Content-Type", "Authorization"],
     supports_credentials=True)

# Thread pool for async operations
executor = ThreadPoolExecutor(max_workers=2)

# Global Model Manager with thread safety
class ThreadSafeModelManager:
    def __init__(self):
        self._lock = threading.RLock()
        self.ml_model_xgboost = None
        self.ml_model_lightgbm = None
        self.ml_label_encoder = None
        self.feature_scaler = None
        self.markov_chain_model = defaultdict(lambda: defaultdict(int))
        self.is_initialized = False
        self.is_training = False
        self.last_training_time = 0
        
        # Model file paths
        self.MODEL_FILE_XGBOOST = 'baccarat_ml_model_xgboost.json'
        self.MODEL_FILE_LIGHTGBM = 'baccarat_ml_model_lightgbm.txt'
        self.MODEL_FILE_ENCODER = 'baccarat_ml_label_encoder.joblib'
        self.MODEL_FILE_SCALER = 'baccarat_ml_feature_scaler.joblib'
    
    def set_training_status(self, status):
        with self._lock:
            self.is_training = status
            if status:
                self.last_training_time = time.time()
    
    def get_training_status(self):
        with self._lock:
            return self.is_training
    
    def should_skip_training(self, min_interval=30):
        """Prevent too frequent retraining"""
        with self._lock:
            return (time.time() - self.last_training_time) < min_interval

# Initialize model manager
model_manager = ThreadSafeModelManager()

# Constants
LOOK_BACK = 10
MARKOV_LOOK_BACK = 3
MIN_TRAINING_DATA = 30
MAX_HISTORY_SIZE = 10000  # Prevent unlimited growth

# Thread-safe game history with size limit
class GameHistory:
    def __init__(self, max_size=MAX_HISTORY_SIZE):
        self._history = []
        self._lock = threading.RLock()
        self._max_size = max_size
    
    def get_history(self):
        with self._lock:
            return self._history.copy()
    
    def set_history(self, new_history):
        with self._lock:
            # Limit history size to prevent memory issues
            if len(new_history) > self._max_size:
                self._history = new_history[-self._max_size:]
                logger.warning(f"History truncated to {self._max_size} records")
            else:
                self._history = new_history.copy()
    
    def clear_history(self):
        with self._lock:
            self._history = []
    
    def size(self):
        with self._lock:
            return len(self._history)

game_history = GameHistory()

# Error handling decorator
def handle_errors(f):
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except ValueError as e:
            logger.warning(f"Validation error in {f.__name__}: {e}")
            return jsonify({"error": f"Invalid input: {str(e)}"}), 400
        except Exception as e:
            logger.error(f"Server error in {f.__name__}: {e}")
            return jsonify({"error": "Internal server error"}), 500
    decorated_function.__name__ = f.__name__
    return decorated_function

# Markov chain functions
def update_markov_chain(history_data):
    """Update Markov chain model"""
    with model_manager._lock:
        model_manager.markov_chain_model = defaultdict(lambda: defaultdict(int))
        
        if len(history_data) < MARKOV_LOOK_BACK + 1:
            return
        
        for i in range(len(history_data) - MARKOV_LOOK_BACK):
            current_state = tuple(history_data[i : i + MARKOV_LOOK_BACK])
            next_state = history_data[i + MARKOV_LOOK_BACK]
            model_manager.markov_chain_model[current_state][next_state] += 1

def predict_markov_chain(history_slice):
    """Markov chain prediction"""
    if len(history_slice) < MARKOV_LOOK_BACK:
        return {'B': 1/3, 'P': 1/3, 'T': 1/3}
    
    current_state = tuple(history_slice[-MARKOV_LOOK_BACK:])
    
    with model_manager._lock:
        if current_state not in model_manager.markov_chain_model:
            return {'B': 1/3, 'P': 1/3, 'T': 1/3}
        
        transitions = model_manager.markov_chain_model[current_state]
        total_transitions = sum(transitions.values())
        
        if total_transitions == 0:
            return {'B': 1/3, 'P': 1/3, 'T': 1/3}
        
        probabilities = {
            outcome: count / total_transitions
            for outcome, count in transitions.items()
        }
        
        for outcome in ['B', 'P', 'T']:
            if outcome not in probabilities:
                probabilities[outcome] = 0.0
        
        return probabilities

# Pattern recognition functions
def is_pattern_long_run(history_slice, min_len=5):
    if len(history_slice) < min_len:
        return 0
    last_outcome = history_slice[-1]
    if last_outcome == 'T':
        return 0
    count = 0
    for i in range(1, len(history_slice) + 1):
        if history_slice[-i] == last_outcome:
            count += 1
        else:
            break
    return 1 if count >= min_len else 0

def is_pattern_single_jump(history_slice, min_len=4):
    if len(history_slice) < min_len:
        return 0
    is_single_jump = True
    for i in range(1, min_len):
        if history_slice[-i] == history_slice[-(i+1)]:
            is_single_jump = False
            break
    if 'T' in history_slice[-min_len:]:
        is_single_jump = False
    return 1 if is_single_jump else 0

# Feature engineering functions
def encode_result_for_ml(result):
    if result == 'B':
        return [1, 0, 0]
    elif result == 'P':
        return [0, 1, 0]
    elif result == 'T':
        return [0, 0, 1]
    return [0, 0, 0]

def get_outcome_ratios(history_slice, outcome_type):
    if not history_slice:
        return 0.0
    count = history_slice.count(outcome_type)
    return count / len(history_slice)

def get_recent_trend(history_slice, window=10):
    if len(history_slice) < window:
        return 0.0
    recent = history_slice[-window:]
    b_count = recent.count('B')
    p_count = recent.count('P')
    if b_count + p_count == 0:
        return 0.0
    return (b_count - p_count) / (b_count + p_count)

def get_streak_length(history_slice):
    if not history_slice:
        return 0
    current = history_slice[-1]
    if current not in ['B', 'P']:
        return 0
    streak = 1
    for i in range(2, len(history_slice) + 1):
        if history_slice[-i] == current:
            streak += 1
        else:
            break
    return streak

def prepare_simplified_features(history_data, look_back=LOOK_BACK):
    """Prepare features for ML models"""
    if len(history_data) < look_back:
        return None
    
    features = []
    
    # Recent sequence encoding
    recent_sequence = history_data[-look_back:]
    encoded_sequence_flat = []
    for res in recent_sequence:
        encoded_sequence_flat.extend(encode_result_for_ml(res))
    features.extend(encoded_sequence_flat)
    
    # Basic statistics
    features.append(get_outcome_ratios(history_data, 'B'))
    features.append(get_outcome_ratios(history_data, 'P'))
    features.append(get_outcome_ratios(history_data, 'T'))
    features.append(get_recent_trend(history_data, 10))
    features.append(get_streak_length(history_data))
    
    # Pattern features
    features.append(is_pattern_long_run(history_data[-30:], min_len=5))
    features.append(is_pattern_single_jump(history_data[-30:], min_len=4))
    
    return np.array(features)

# Model building functions
def build_lightgbm_model(num_features, num_classes):
    model = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=num_classes,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        verbosity=-1
    )
    return model

def build_xgboost_model(num_features, num_classes):
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=num_classes,
        eval_metric='mlogloss',
        use_label_encoder=False,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1
    )
    return model

# Training functions
def prepare_training_data(history_data, look_back=LOOK_BACK):
    X_features = []
    y = []
    
    local_label_encoder = LabelEncoder()
    local_label_encoder.fit(['B', 'P', 'T'])
    
    min_required_history = max(look_back + 1, MIN_TRAINING_DATA)
    if len(history_data) < min_required_history:
        return np.array([]), np.array([]), local_label_encoder
    
    for i in range(len(history_data) - look_back):
        current_context = history_data[:i + look_back]
        features = prepare_simplified_features(current_context, look_back)
        
        if features is not None:
            X_features.append(features)
            y.append(local_label_encoder.transform([history_data[i + look_back]])[0])
    
    if not X_features:
        return np.array([]), np.array([]), local_label_encoder
    
    return np.array(X_features), np.array(y), local_label_encoder

def train_models_async(history_data):
    """Train models asynchronously"""
    def _train():
        try:
            model_manager.set_training_status(True)
            success, message = train_and_save_models(history_data)
            logger.info(f"Async training completed: {message}")
        except Exception as e:
            logger.error(f"Async training failed: {e}")
        finally:
            model_manager.set_training_status(False)
    
    executor.submit(_train)

def train_and_save_models(history_data):
    """Train and save models"""
    min_required_history = max(LOOK_BACK + 1, MIN_TRAINING_DATA)
    if len(history_data) < min_required_history:
        return False, f"Insufficient training data ({len(history_data)} records)."
    
    X_features, y_labels, current_label_encoder = prepare_training_data(history_data, LOOK_BACK)
    
    if len(X_features) == 0:
        return False, "No training data available."
    
    with model_manager._lock:
        model_manager.ml_label_encoder = current_label_encoder
        model_manager.feature_scaler = StandardScaler()
        X_features_scaled = model_manager.feature_scaler.fit_transform(X_features)
        
        num_classes = len(model_manager.ml_label_encoder.classes_)
        
        # Train LightGBM
        try:
            lgb_model = build_lightgbm_model(X_features_scaled.shape[1], num_classes)
            lgb_model.fit(X_features_scaled, y_labels)
            lgb_model.booster_.save_model(model_manager.MODEL_FILE_LIGHTGBM)
            model_manager.ml_model_lightgbm = lgb_model
            logger.info("LightGBM model trained successfully.")
        except Exception as e:
            logger.error(f"LightGBM training failed: {e}")
            model_manager.ml_model_lightgbm = None
        
        # Train XGBoost
        try:
            xgb_model = build_xgboost_model(X_features_scaled.shape[1], num_classes)
            xgb_model.fit(X_features_scaled, y_labels)
            xgb_model.save_model(model_manager.MODEL_FILE_XGBOOST)
            model_manager.ml_model_xgboost = xgb_model
            logger.info("XGBoost model trained successfully.")
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}")
            model_manager.ml_model_xgboost = None
        
        # Save components
        try:
            joblib.dump(current_label_encoder, model_manager.MODEL_FILE_ENCODER)
            joblib.dump(model_manager.feature_scaler, model_manager.MODEL_FILE_SCALER)
        except Exception as e:
            logger.error(f"Failed to save components: {e}")
        
        # Update Markov chain
        update_markov_chain(history_data)
        
        if model_manager.ml_model_lightgbm is not None or model_manager.ml_model_xgboost is not None:
            model_manager.is_initialized = True
            return True, "Models trained successfully."
        else:
            return False, "Model training failed."

def load_ml_models():
    """Load existing models"""
    try:
        if os.path.exists(model_manager.MODEL_FILE_ENCODER):
            model_manager.ml_label_encoder = joblib.load(model_manager.MODEL_FILE_ENCODER)
        else:
            model_manager.ml_label_encoder = LabelEncoder()
            model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
    except Exception as e:
        logger.error(f"Failed to load encoder: {e}")
        model_manager.ml_label_encoder = LabelEncoder()
        model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
    
    try:
        if os.path.exists(model_manager.MODEL_FILE_SCALER):
            model_manager.feature_scaler = joblib.load(model_manager.MODEL_FILE_SCALER)
        else:
            model_manager.feature_scaler = StandardScaler()
    except Exception as e:
        logger.error(f"Failed to load scaler: {e}")
        model_manager.feature_scaler = StandardScaler()
    
    try:
        if os.path.exists(model_manager.MODEL_FILE_LIGHTGBM):
            model_manager.ml_model_lightgbm = lgb.Booster(model_file=model_manager.MODEL_FILE_LIGHTGBM)
        else:
            model_manager.ml_model_lightgbm = None
    except Exception as e:
        logger.error(f"Failed to load LightGBM: {e}")
        model_manager.ml_model_lightgbm = None
    
    try:
        if os.path.exists(model_manager.MODEL_FILE_XGBOOST):
            model_manager.ml_model_xgboost = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
            model_manager.ml_model_xgboost.load_model(model_manager.MODEL_FILE_XGBOOST)
        else:
            model_manager.ml_model_xgboost = None
    except Exception as e:
        logger.error(f"Failed to load XGBoost: {e}")
        model_manager.ml_model_xgboost = None
    
    model_manager.is_initialized = (
        model_manager.ml_model_lightgbm is not None or 
        model_manager.ml_model_xgboost is not None
    )
    
    return model_manager.is_initialized

@app.before_request
def initialize_models():
    """Initialize models on startup"""
    if not hasattr(g, 'models_initialized'):
        logger.info("Loading ML models on startup...")
        try:
            if (os.path.exists(model_manager.MODEL_FILE_LIGHTGBM) or 
                os.path.exists(model_manager.MODEL_FILE_XGBOOST)):
                load_ml_models()
                logger.info("Models loaded successfully.")
            else:
                logger.info("No existing models found.")
        except Exception as e:
            logger.error(f"Model loading error: {e}")
        g.models_initialized = True

# Prediction function
def predict_next_outcome(history_data):
    """Predict next outcome using available models"""
    if model_manager.ml_label_encoder is None:
        return "Label encoder not ready."
    
    results = {}
    
    # Markov prediction
    if len(history_data) >= MARKOV_LOOK_BACK:
        markov_probs = predict_markov_chain(history_data)
        markov_pred = max(markov_probs, key=markov_probs.get)
        results['markov'] = {
            "prediction": markov_pred,
            "probabilities": markov_probs,
            "confidence": markov_probs[markov_pred],
            "source": "markov"
        }
    
    # ML model predictions
    features_scaled = None
    if len(history_data) >= max(LOOK_BACK, MIN_TRAINING_DATA):
        try:
            features = prepare_simplified_features(history_data)
            if (features is not None and 
                model_manager.feature_scaler is not None and
                hasattr(model_manager.feature_scaler, 'n_features_in_')):
                features_scaled = model_manager.feature_scaler.transform([features])
        except Exception as e:
            logger.error(f"Feature preparation failed: {e}")
    
    # LightGBM prediction
    if model_manager.ml_model_lightgbm is not None and features_scaled is not None:
        try:
            with model_manager._lock:
                lgb_probs = model_manager.ml_model_lightgbm.predict(features_scaled)
                lgb_pred_idx = np.argmax(lgb_probs)
                lgb_pred = model_manager.ml_label_encoder.inverse_transform([lgb_pred_idx])[0]
                
                lgb_prob_dict = {
                    model_manager.ml_label_encoder.inverse_transform([i])[0]: float(lgb_probs[0][i])
                    for i in range(len(lgb_probs[0]))
                }
                results['lightgbm'] = {
                    "prediction": lgb_pred,
                    "probabilities": lgb_prob_dict,
                    "confidence": float(lgb_probs[0][lgb_pred_idx]),
                    "source": "lightgbm"
                }
        except Exception as e:
            logger.error(f"LightGBM prediction error: {e}")
    
    # XGBoost prediction
    if model_manager.ml_model_xgboost is not None and features_scaled is not None:
        try:
            with model_manager._lock:
                xgb_probs = model_manager.ml_model_xgboost.predict_proba(features_scaled)[0]
                xgb_pred_idx = np.argmax(xgb_probs)
                xgb_pred = model_manager.ml_label_encoder.inverse_transform([xgb_pred_idx])[0]
                
                xgb_prob_dict = {
                    model_manager.ml_label_encoder.inverse_transform([i])[0]: float(xgb_probs[i])
                    for i in range(len(xgb_probs))
                }
                results['xgboost'] = {
                    "prediction": xgb_pred,
                    "probabilities": xgb_prob_dict,
                    "confidence": float(xgb_probs[xgb_pred_idx]),
                    "source": "xgboost"
                }
        except Exception as e:
            logger.error(f"XGBoost prediction error: {e}")
    
    # Select best result
    best_result = None
    candidates = []
    
    if 'lightgbm' in results and results['lightgbm']['confidence'] > 0.35:
        candidates.append(results['lightgbm'])
    if 'xgboost' in results and results['xgboost']['confidence'] > 0.35:
        candidates.append(results['xgboost'])
    
    if candidates:
        best_result = max(candidates, key=lambda x: x['confidence'])
    
    if best_result is None or best_result['confidence'] < 0.4:
        if 'markov' in results:
            best_result = results['markov']
        else:
            return {
                "prediction": "OBSERVE",
                "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
                "confidence": 1/3,
                "source": "fallback"
            }
    
    return best_result

# Input validation
def validate_history_data(data):
    """Validate history data"""
    if not isinstance(data, dict):
        raise ValueError("Data must be a JSON object")
    
    history = data.get('history', [])
    if not isinstance(history, list):
        raise ValueError("History must be an array")
    
    valid_outcomes = {'B', 'P', 'T'}
    validated_history = []
    
    for item in history:
        if not isinstance(item, str):
            raise ValueError(f"Invalid outcome type: {type(item)}")
        
        item_upper = item.upper()
        if item_upper not in valid_outcomes:
            raise ValueError(f"Invalid outcome: {item}")
        
        validated_history.append(item_upper)
    
    return validated_history

# Flask routes
@app.route('/')
@handle_errors
def home():
    """API homepage"""
    return jsonify({
        "message": "Baccarat Prediction API is running",
        "endpoints": {
            "GET /": "This homepage",
            "GET /status": "Check model status",
            "POST /predict": "Predict next outcome",
            "POST /train": "Train model",
            "POST /recommendation": "Get betting recommendation",
            "GET /api/history": "Get game history",
            "POST /api/history": "Save game history",
            "DELETE /api/history": "Clear game history",
            "GET /stats": "Get statistics"
        }
    })

@app.route('/predict', methods=['POST'])
@handle_errors
def predict():
    """Predict next outcome"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    
    history = validate_history_data(data)
    if not history:
        return jsonify({"error": "Please provide history data"}), 400
    
    result = predict_next_outcome(history)
    if isinstance(result, str):
        return jsonify({"error": result}), 400
    
    return jsonify(result)

@app.route('/train', methods=['POST'])
@handle_errors
def train_model_endpoint():
    """Train model endpoint"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    
    history = validate_history_data(data)
    if not history:
        return jsonify({"error": "Please provide history data"}), 400
    
    success, message = train_and_save_models(history)
    if success:
        return jsonify({"message": message}), 200
    else:
        return jsonify({"error": message}), 500

@app.route('/api/history', methods=['GET', 'POST', 'DELETE'])
@handle_errors
def handle_history_api():
    """Handle history API"""
    if request.method == 'POST':
        data = request.get_json()
        if not data:
            return jsonify({"error": "Please provide JSON data"}), 400
        
        if isinstance(data, list):
            history_data = [item.upper() for item in data if item.upper() in ['B', 'P', 'T']]
        else:
            history_data = validate_history_data(data)
        
        game_history.set_history(history_data)
        
        # Async training to avoid blocking
        if len(history_data) >= max(LOOK_BACK + 1, MIN_TRAINING_DATA) and not model_manager.should_skip_training():
            train_models_async(history_data)
            logger.info(f"Started async training with {len(history_data)} records")
        else:
            update_markov_chain(history_data)
            logger.info(f"Updated Markov chain with {len(history_data)} records")
        
        return jsonify({
            "message": "History saved successfully",
            "records": len(history_data)
        }), 200
        
    elif request.method == 'GET':
        return jsonify(game_history.get_history()), 200
        
    elif request.method == 'DELETE':
        game_history.clear_history()
        model_manager.is_initialized = False
        return jsonify({"message": "History cleared successfully"}), 200
    
    return jsonify({"error": "Method not allowed"}), 405

@app.route('/status', methods=['GET'])
@handle_errors
def status():
    """Check model status"""
    return jsonify({
        "xgboost_model_loaded": model_manager.ml_model_xgboost is not None,
        "lightgbm_model_loaded": model_manager.ml_model_lightgbm is not None,
        "encoder_loaded": model_manager.ml_label_encoder is not None,
        "scaler_loaded": model_manager.feature_scaler is not None,
        "current_history_length": game_history.size(),
        "is_initialized": model_manager.is_initialized,
        "is_training": model_manager.get_training_status()
    })

@app.route('/recommendation', methods=['POST'])
@handle_errors
def get_recommendation():
    """Get betting recommendation"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    
    history = validate_history_data(data)
    if not history:
        return jsonify({"error": "Please provide history data"}), 400
    
    result = predict_next_outcome(history)
    if isinstance(result, str):
        return jsonify({"error": result}), 400
    
    prediction = result["prediction"]
    confidence = result["confidence"]
    source = result.get("source", "unknown")
    
    if prediction == "OBSERVE" or confidence < 0.4:
        recommendation = "Wait and observe"
        bet_amount = "No bet"
    elif confidence < 0.6:
        recommendation = f"Light bet on {prediction} (source: {source})"
        bet_amount = "Small"
    elif confidence < 0.8:
        recommendation = f"Moderate bet on {prediction} (source: {source})"
        bet_amount = "Medium"
    else:
        recommendation = f"Strong bet on {prediction} (source: {source})"
        bet_amount = "Large"
    
    return jsonify({
        "prediction": prediction,
        "probabilities": result["probabilities"],
        "confidence": confidence,
        "recommendation": recommendation,
        "bet_amount": bet_amount,
        "source_model": source
    })

@app.route('/stats', methods=['GET'])
@handle_errors
def get_stats():
    """Get quick statistics"""
    history_data = game_history.get_history()
    total = len(history_data)
    
    if total == 0:
        return jsonify({
            "total_games": 0,
            "banker_wins": 0,
            "player_wins": 0,
            "ties": 0,
            "banker_ratio": 0,
            "player_ratio": 0,
            "tie_ratio": 0
        })
    
    banker_count = history_data.count('B')
    player_count = history_data.count('P')
    tie_count = history_data.count('T')
    
    return jsonify({
        "total_games": total,
        "banker_wins": banker_count,
        "player_wins": player_count,
        "ties": tie_count,
        "banker_ratio": round(banker_count / total, 3),
        "player_ratio": round(player_count / total, 3),
        "tie_ratio": round(tie_count / total, 3)
    })

# Error handlers
@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Server Error: {error}")
    return jsonify({"error": "Internal server error"}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Resource not found"}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Method not allowed"}), 405

# Cleanup on shutdown
import atexit

def cleanup():
    """Clean up resources on shutdown"""
    executor.shutdown(wait=False)

atexit.register(cleanup)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    
    app.run(
        host='0.0.0.0',
        port=port,
        debug=debug,
        threaded=True
    )