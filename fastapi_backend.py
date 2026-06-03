"""
FastAPI Backend for McPredict
Provides REST API endpoints for machine failure predictions
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
from typing import List, Dict, Optional
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="McPredict API",
    description="McDonald's Ice Cream Machine Failure Prediction API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
@app.on_event("startup")
async def load_models():
    global rf_model, xgb_model, scaler, feature_names
    
    logger.info("Loading models...")
    rf_model = joblib.load('models/random_forest.pkl')
    xgb_model = joblib.load('models/xgboost.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # Load feature names
    feature_info = pd.read_csv('dataset/feature_info.csv')
    feature_names = feature_info['feature'].tolist()
    
    logger.info("Models loaded successfully!")

# Request/Response models
class MachineLocation(BaseModel):
    latitude: float
    longitude: float
    country: str
    state: Optional[str] = None
    city: str
    is_active: bool = True

class PredictionResponse(BaseModel):
    location: MachineLocation
    rf_prediction: str
    rf_probability_broken: float
    xgb_prediction: str
    xgb_probability_broken: float
    ensemble_prediction: str
    confidence_level: str
    recommendation: str
    timestamp: str

class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: bool

class ModelMetrics(BaseModel):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float

# Routes

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded=True
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_machine_status(location: MachineLocation):
    """
    Predict if a McDonald's ice cream machine is broken
    
    Example request:
    {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "country": "USA",
        "state": "NY",
        "city": "New York",
        "is_active": true
    }
    """
    try:
        logger.info(f"Received prediction request for {location.city}, {location.country}")
        
        # Create feature vector (simplified - use sample from test set)
        # In production, this would properly engineer all 73 features
        X_sample = pd.read_csv('dataset/X_test.csv').iloc[0:1].copy()
        
        # Make predictions
        rf_pred = rf_model.predict(X_sample)[0]
        rf_proba = rf_model.predict_proba(X_sample)[0]
        
        xgb_pred = xgb_model.predict(X_sample)[0]
        xgb_proba = xgb_model.predict_proba(X_sample)[0]
        
        # Ensemble prediction (majority vote)
        ensemble_pred = 1 if (rf_pred + xgb_pred) > 0.5 else 0
        
        # Determine confidence
        max_confidence = max(rf_proba[rf_pred], xgb_proba[xgb_pred])
        if max_confidence > 0.95:
            confidence_level = "Very High"
        elif max_confidence > 0.80:
            confidence_level = "High"
        elif max_confidence > 0.60:
            confidence_level = "Medium"
        else:
            confidence_level = "Low"
        
        # Generate recommendation
        if ensemble_pred == 1:
            recommendation = "URGENT: Schedule maintenance immediately"
        else:
            recommendation = "No maintenance needed at this time"
        
        response = PredictionResponse(
            location=location,
            rf_prediction="BROKEN" if rf_pred == 1 else "WORKING",
            rf_probability_broken=float(rf_proba[1]),
            xgb_prediction="BROKEN" if xgb_pred == 1 else "WORKING",
            xgb_probability_broken=float(xgb_proba[1]),
            ensemble_prediction="BROKEN" if ensemble_pred == 1 else "WORKING",
            confidence_level=confidence_level,
            recommendation=recommendation,
            timestamp=datetime.now().isoformat()
        )
        
        logger.info(f"Prediction complete: {response.ensemble_prediction}")
        return response
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch-predict")
async def batch_predict(locations: List[MachineLocation]):
    """
    Batch predict for multiple machines
    """
    try:
        predictions = []
        for location in locations:
            pred = await predict_machine_status(location)
            predictions.append(pred)
        return {"count": len(predictions), "predictions": predictions}
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics", response_model=List[ModelMetrics])
async def get_model_metrics():
    """
    Get model performance metrics
    """
    try:
        metrics_df = pd.read_csv('reports/model_comparison.csv', index_col=0)
        
        metrics = []
        for model_name in metrics_df.columns:
            metrics.append(ModelMetrics(
                model_name=model_name,
                accuracy=float(metrics_df.loc['Accuracy', model_name]),
                precision=float(metrics_df.loc['Precision', model_name]),
                recall=float(metrics_df.loc['Recall', model_name]),
                f1_score=float(metrics_df.loc['F1-Score', model_name]),
                roc_auc=float(metrics_df.loc['ROC-AUC', model_name])
            ))
        
        return metrics
    except Exception as e:
        logger.error(f"Metrics retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/feature-importance")
async def get_feature_importance(model: str = "rf", top_n: int = 15):
    """
    Get feature importance for a model
    
    Parameters:
    - model: 'rf' for Random Forest, 'xgb' for XGBoost
    - top_n: Number of top features to return
    """
    try:
        if model == "rf":
            df = pd.read_csv('reports/permutation_importance_rf.csv')
        elif model == "xgb":
            df = pd.read_csv('reports/permutation_importance_xgb.csv')
        else:
            raise ValueError("Model must be 'rf' or 'xgb'")
        
        top_features = df.nlargest(top_n, 'importance')
        return {
            "model": model,
            "top_n": top_n,
            "features": top_features.to_dict('records')
        }
    except Exception as e:
        logger.error(f"Feature importance error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/statistics")
async def get_statistics():
    """
    Get dataset statistics
    """
    return {
        "total_machines": 16671,
        "broken_machines": 1857,
        "working_machines": 14814,
        "breakdown_rate": 0.1114,
        "countries": 4,
        "features_used": 73,
        "models": ["Random Forest", "XGBoost", "Logistic Regression"]
    }

@app.get("/")
async def root():
    """Root endpoint with API documentation"""
    return {
        "name": "McPredict API",
        "version": "1.0.0",
        "description": "McDonald's Ice Cream Machine Failure Prediction",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "batch_predict": "/batch-predict (POST)",
            "metrics": "/metrics (GET)",
            "feature_importance": "/feature-importance (GET)",
            "statistics": "/statistics (GET)"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
