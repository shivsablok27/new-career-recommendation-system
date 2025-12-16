import numpy as np
import pandas as pd
import joblib
import os

# ==========================================
# CONSTANTS & CONFIGURATION
# ==========================================
# In production, we assume models are in a local 'models' folder relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Mapping to standard labels for ensemble averaging
CAREER_MAP = {
    'Data_Science_AI_ML': 'Data Science & AI',
    'Software_Developer': 'Software Development',
    'Tech_Project_Manager': 'Project Management / UX',
    'Data Science / AI / ML': 'Data Science & AI',
    'Software / Backend Development': 'Software Development',
    'Product / Project / UX': 'Project Management / UX'
}

class CareerEnsemblePredictor:
    def __init__(self):
        self.load_artifacts()

    def load_artifacts(self):
        """Loads all trained models, scalers, and encoders from local models dir."""
        try:
            # RIASEC Artifacts
            self.model_personal = joblib.load(os.path.join(MODELS_DIR, "logistic_regression_model.joblib"))
            self.scaler_personal = joblib.load(os.path.join(MODELS_DIR, "supervised_scaler.joblib"))
            self.le_personal = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))

            # Reading Artifacts
            self.model_reading = joblib.load(os.path.join(MODELS_DIR, "logreg_reading_model.joblib"))
            self.scaler_reading = joblib.load(os.path.join(MODELS_DIR, "readingscaler.joblib"))
            self.le_reading = joblib.load(os.path.join(MODELS_DIR, "labelencoder_reading.joblib"))
            self.ohe_reading = joblib.load(os.path.join(MODELS_DIR, "reading_ohe.joblib"))
            
            print("✅ All models loaded successfully from:", MODELS_DIR)
        except FileNotFoundError as e:
            print(f"❌ Error loading models: {e}")
            raise

    def preprocess_personality(self, inputs):
        """Preprocesses raw personality scores."""
        features = [
            inputs['R'], inputs['I'], inputs['A'], inputs['S'], inputs['E'], inputs['C'], 
            inputs['O'], inputs['C2'], inputs['E2'], inputs['A2'], inputs['N']
        ]
        return self.scaler_personal.transform([features])

    def preprocess_reading(self, inputs):
        """Preprocesses reading comprehension inputs."""
        def norm(v): return (v - 1) / 4.0
        
        q_pat = [norm(inputs['Qpattern1']), norm(inputs['Qpattern2'])]
        q_prob = [norm(inputs['Qprobsolve1']), norm(inputs['Qprobsolve2'])]
        q_mgmt = [norm(inputs['Qmgmt1']), norm(inputs['Qmgmt2'])]
        
        pattern_focus = np.mean(q_pat)
        problem_solving_focus = np.mean(q_prob)
        management_design_focus = np.mean(q_mgmt)
        
        attention_consistency = 1 - np.std([pattern_focus, problem_solving_focus, management_design_focus])
        
        act = inputs['chosenActivity']
        if 'Discovering hidden trends' in act:
            align = pattern_focus
        elif 'Fixing a broken system' in act:
            align = problem_solving_focus
        else:
            align = management_design_focus
            
        engagement_score = min(len(inputs['freeText']) / 500.0, 1.0)
        
        cat_data = pd.DataFrame([{
            'chosenActivity': inputs['chosenActivity'],
            'chosenProjWork': inputs['chosenProjWork'],
            'chosenTeam': inputs['chosenTeam']
        }])
        
        cat_encoded = self.ohe_reading.transform(cat_data)
        
        numeric_features = np.array([
            pattern_focus, problem_solving_focus, management_design_focus,
            attention_consistency, align, engagement_score
        ]).reshape(1, -1)
        
        X_combined = np.hstack([numeric_features, cat_encoded])
        return self.scaler_reading.transform(X_combined)

    def predict(self, inputs):
        """Main prediction logic."""
        # Personality Model
        X_p = self.preprocess_personality(inputs)
        probs_p_raw = self.model_personal.predict_proba(X_p)[0]
        classes_p = self.le_personal.classes_
        probs_p = {CAREER_MAP.get(k, k): v for k, v in zip(classes_p, probs_p_raw)}

        # Reading Model
        X_r = self.preprocess_reading(inputs)
        probs_r_raw = self.model_reading.predict_proba(X_r)[0]
        classes_r = self.le_reading.classes_
        probs_r = {CAREER_MAP.get(k, k): v for k, v in zip(classes_r, probs_r_raw)}

        # Ensemble
        final_probs = {}
        all_labels = set(probs_p.keys()) | set(probs_r.keys())
        
        for label in all_labels:
            p_score = probs_p.get(label, 0.0)
            r_score = probs_r.get(label, 0.0)
            final_probs[label] = (p_score + r_score) / 2.0

        ranked_careers = sorted(final_probs.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "recommended_career": ranked_careers[0][0],
            "confidence_scores": final_probs,
            "details": {
                "personality_model_probs": probs_p,
                "reading_model_probs": probs_r
            }
        }
