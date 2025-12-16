from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal, Dict
import uvicorn
import os
from ensemble_predictor import CareerEnsemblePredictor

# Initialize API
app = FastAPI(
    title="Career Ensemble API",
    description="API for predicting career paths based on Personality (RIASEC+Big5) and Cognitive Reading profiles.",
    version="1.0"
)

# Initialize Logic Hook
predictor = None

@app.on_event("startup")
def load_model():
    global predictor
    try:
        predictor = CareerEnsemblePredictor()
        print("✅ Ensemble Predictor Loaded Successfully")
    except Exception as e:
        print(f"❌ Failed to load predictive models: {e}")
        raise RuntimeError("Model loading failed")

# --- Pydantic Data Models ---
class CareerInput(BaseModel):
    # Personality - RIASEC (0.0 to 1.0)
    R: float = Field(..., ge=0.0, le=1.0, description="Realistic Score")
    I: float = Field(..., ge=0.0, le=1.0, description="Investigative Score")
    A: float = Field(..., ge=0.0, le=1.0, description="Artistic Score")
    S: float = Field(..., ge=0.0, le=1.0, description="Social Score")
    E: float = Field(..., ge=0.0, le=1.0, description="Enterprising Score")
    C: float = Field(..., ge=0.0, le=1.0, description="Conventional Score")

    # Personality - Big Five (0.0 to 1.0)
    O: float = Field(..., ge=0.0, le=1.0, description="Openness Score")
    C2: float = Field(..., ge=0.0, le=1.0, description="Conscientiousness Score")
    E2: float = Field(..., ge=0.0, le=1.0, description="Extraversion Score")
    A2: float = Field(..., ge=0.0, le=1.0, description="Agreeableness Score")
    N: float = Field(..., ge=0.0, le=1.0, description="Neuroticism Score")

    # Reading Task - Set 1 (1 to 5)
    Qpattern1: int = Field(..., ge=1, le=5)
    Qprobsolve1: int = Field(..., ge=1, le=5)
    Qmgmt1: int = Field(..., ge=1, le=5)

    # Reading Task - Set 2 (1 to 5)
    Qpattern2: int = Field(..., ge=1, le=5)
    Qprobsolve2: int = Field(..., ge=1, le=5)
    Qmgmt2: int = Field(..., ge=1, le=5)

    # Reading Task - Categorical Choices
    chosenActivity: Literal[
        'Discovering hidden trends or logical patterns',
        'Fixing a broken system or solving a technical problem',
        'Designing or improving the visual and user experience'
    ]
    chosenProjWork: Literal[
        'Analyzing data to understand behaviour or predict outcomes',
        'Building backend logic or solving programming/technical issues',
        'Designing user interfaces and ensuring smooth interaction'
    ]
    chosenTeam: Literal[
        'Observation and analysis team',
        'Technical troubleshooting team',
        'Design and presentation team'
    ]

    # Reflection
    freeText: str = Field(..., min_length=1)

    class Config:
        json_schema_extra = {
            "example": {
                "R": 0.3, "I": 0.95, "A": 0.4, "S": 0.3, "E": 0.4, "C": 0.8,
                "O": 0.85, "C2": 0.8, "E2": 0.3, "A2": 0.5, "N": 0.2,
                "Qpattern1": 5, "Qprobsolve1": 3, "Qmgmt1": 2,
                "Qpattern2": 5, "Qprobsolve2": 3, "Qmgmt2": 2,
                "chosenActivity": "Discovering hidden trends or logical patterns",
                "chosenProjWork": "Analyzing data to understand behaviour or predict outcomes",
                "chosenTeam": "Observation and analysis team",
                "freeText": "I am fascinated by using statistical methods to uncover hidden patterns in large datasets."
            }
        }

class BreakdownOutput(BaseModel):
    personality_model: Dict[str, float]
    reading_model: Dict[str, float]

class PredictionOutput(BaseModel):
    recommended_career: str
    all_jobs_confidences: Dict[str, float]
    breakdown: BreakdownOutput

@app.get("/")
def health_check():
    return {"status": "active", "message": "Career Ensemble API is running. POST to /predict to get results."}

@app.post("/predict", response_model=PredictionOutput)
def predict_career(data: CareerInput):
    if not predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert Pydantic model to dict
        inputs = data.dict()
        
        # Run prediction
        result = predictor.predict(inputs)
        
        # Extract details
        target_probs = result['confidence_scores']
        details = result['details']
        
        # Structure response as requested
        response = {
            "recommended_career": result['recommended_career'],
            "all_jobs_confidences": target_probs,
            "breakdown": {
                "personality_model": details['personality_model_probs'],
                "reading_model": details['reading_model_probs']
            }
        }

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# For debugging purposes
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
