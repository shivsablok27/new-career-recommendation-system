import streamlit as st
import numpy as np
import pandas as pd
from fpdf import FPDF
import base64
import matplotlib.pyplot as plt
import tempfile
import os
from ensemble_predictor import CareerEnsemblePredictor

# Page Config
st.set_page_config(page_title="Career Guide AI v5.0", page_icon="🚀", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #f0f2f6; }
    h1 { color: #1e3a8a; text-align: center; font-family: 'Helvetica Neue', sans-serif; font-weight: 700; padding: 2rem 0; }
    h2, h3 { color: #1e3a8a; font-family: 'Helvetica Neue', sans-serif; }
    .stButton>button { 
        width: 100%; 
        background: linear-gradient(90deg, #3b82f6 0%, #1e3a8a 100%); 
        color: white; 
        height: 60px; 
        font-size: 24px; 
        border-radius: 12px; 
        border: none;
        transition: transform 0.2s;
    }
    .stButton>button:hover { transform: scale(1.02); }
    .passage-box { 
        background-color: #ffffff; 
        padding: 30px; 
        border-radius: 15px; 
        border-left: 6px solid #3b82f6; 
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin-bottom: 30px; 
        font-family: 'Georgia', serif; 
        font-size: 1.15em; 
        line-height: 1.8; 
        color: #374151;
    }
    .question-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        margin-bottom: 15px;
        min-height: 150px; /* Ensure uniform height for aesthetics */
    }
    .quest-text { font-weight: 600; color: #1f2937; margin-bottom: 10px; font-size: 1.05em; }
    .results-card { 
        background: linear-gradient(135deg, #ffffff 0%, #f3f4f6 100%);
        padding: 40px; 
        border-radius: 20px; 
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); 
        text-align: center; 
        margin: 30px 0;
        border: 1px solid #e5e7eb;
    }
    .breakdown-table {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Initialize Predictor
@st.cache_resource
def get_predictor():
    return CareerEnsemblePredictor()

try:
    predictor = get_predictor()
except Exception as e:
    st.error(f"Error loading models. Please ensure the 'models' directory is correct. Error: {e}")
    st.stop()

# Helper: Generate Detailed interpretation text
def get_trait_text(score, low_txt, high_txt):
    return high_txt if score > 0.6 else (low_txt if score < 0.4 else f"balanced between {low_txt} and {high_txt}")

def create_pdf_report(name, rec_career, scores, features, details):
    pdf = FPDF()
    pdf.add_page()
    
    # 1. Header
    pdf.set_fill_color(30, 58, 138)  # Dark Blue
    pdf.rect(0, 0, 210, 40, 'F')
    pdf.set_y(10)
    pdf.set_font("Arial", 'B', 24)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 15, txt="Career Assessment Report", ln=True, align='C')
    pdf.set_font("Arial", 'I', 12)
    pdf.cell(0, 10, txt=f"Produced for: {name}", ln=True, align='C')
    pdf.ln(20)

    pdf.set_text_color(0, 0, 0)

    # 2. Executive Summary
    pdf.set_font("Arial", 'B', 16)
    pdf.set_fill_color(230, 230, 230)
    pdf.cell(0, 10, txt="1. Executive Summary", ln=True, fill=True)
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    
    prob = scores[rec_career]
    pdf.multi_cell(0, 6, txt=f"After a rigorous analysis of your personality traits (RIASEC & Big Five) and your cognitive processing style (Reading Comprehension Task), the system has identified a clear match. Your profile aligns most strongly ({prob:.1%}) with the role of:")
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 20)
    pdf.set_text_color(0, 100, 0)
    pdf.cell(0, 15, txt=rec_career.upper(), ln=True, align='C')
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", size=11)
    pdf.ln(5)
    
    # Conditional Close Second Recommendation
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    if len(sorted_scores) > 1:
        top_score = sorted_scores[1][1]
        second_career = sorted_scores[1][0]
        second_score = sorted_scores[1][1]
        
        # Threshold: if second is within 5% of first
        if (top_score - second_score) < 0.05:
            pdf.ln(5)
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 8, txt="Alternative Consideration:", ln=True)
            pdf.set_font("Arial", size=11)
            pdf.multi_cell(0, 6, txt=f"Your profile also shows an alignment with '{second_career}' ({second_score:.1%}). You might consider this career path as a viable alternative depending on your personal interests.")
            pdf.ln(5)

    pdf.ln(5)

    # 3. Chart
    pdf.cell(0, 10, txt="Confidence Breakdown", ln=True)
    plt.figure(figsize=(6, 3))
    colors = ['#4CAF50' if k == rec_career else '#e0e0e0' for k in scores.keys()]
    plt.barh(list(scores.keys()), [v*100 for v in scores.values()], color=colors)
    plt.xlabel('Probability (%)')
    plt.tight_layout()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        plt.savefig(tmp.name)
        chart_path = tmp.name
    pdf.image(chart_path, x=20, w=170)
    pdf.ln(5)
    os.unlink(chart_path)

    # 4. Comprehensive Breakdown
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt="2. Comprehensive Score Breakdown", ln=True, fill=True)
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    
    # Table Header
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(60, 10, "Career Path", 1)
    pdf.cell(40, 10, "Personality Match", 1)
    pdf.cell(40, 10, "Cognitive Match", 1)
    pdf.cell(40, 10, "Final Score", 1)
    pdf.ln()
    
    # Table Rows
    pdf.set_font("Arial", size=11)
    for career, final_score in sorted_scores:
        p_val = details['personality_model_probs'].get(career, 0)
        r_val = details['reading_model_probs'].get(career, 0)
        
        pdf.cell(60, 10, career, 1)
        pdf.cell(40, 10, f"{p_val:.1%}", 1)
        pdf.cell(40, 10, f"{r_val:.1%}", 1)
        pdf.cell(40, 10, f"{final_score:.1%}", 1)
        pdf.ln()
    
    pdf.ln(10)

    # 5. Detailed Personality Analysis
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt="3. Detailed Personality Analysis", ln=True, fill=True)
    pdf.ln(5)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, txt="Big Five Insights:", ln=True)
    pdf.set_font("Arial", size=11)
    
    o_text = get_trait_text(features['O'], "pragmatic", "imaginative")
    c_text = get_trait_text(features['C2'], "flexible", "structured")
    e_text = get_trait_text(features['E2'], "reflective", "social")
    
    pdf.multi_cell(0, 6, txt=f"Your Openness ({features['O']:.2f}) suggests you are {o_text}. "
                             f"Your Conscientiousness ({features['C2']:.2f}) indicates a {c_text} approach. "
                             f"Socially, you lean towards being {e_text} ({features['E2']:.2f}).")
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, txt="Vocational Interests:", ln=True)
    pdf.set_font("Arial", size=11)
    riasec = {'Realistic': features['R'], 'Investigative': features['I'], 'Artistic': features['A'], 
              'Social': features['S'], 'Enterprising': features['E'], 'Conventional': features['C']}
    top_3 = sorted(riasec.items(), key=lambda x: x[1], reverse=True)[:3]
    
    pdf.multi_cell(0, 6, txt=f"Your top interests are {top_3[0][0]}, {top_3[1][0]}, and {top_3[2][0]}.")
    pdf.ln(10)

    # 6. Cognitive Reading Analysis
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt="4. Cognitive Reading Analysis", ln=True, fill=True)
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    
    reading_probs = details['reading_model_probs']
    best_reading = max(reading_probs, key=reading_probs.get)
    
    pdf.multi_cell(0, 6, txt=f"You focused on features associated with '{best_reading}' ({reading_probs[best_reading]:.1%}). "
                             f"You explicitly preferred '{features['chosenActivity']}' and '{features['chosenProjWork']}'.")

    return pdf.output(dest="S").encode("latin1")


# Header
st.title("🚀 Career Indication System")
st.markdown("### <center>Discover Your Ideal Tech Career Path</center>", unsafe_allow_html=True)

# --- SECTION 1: PERSONALITY ---
col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Results Oriented vs People Oriented")
        r = st.slider("Realistic (Practical, Do-er)", 0.0, 1.0, 0.5)
        i = st.slider("Investigative (Analytical, Thinker)", 0.0, 1.0, 0.5)
        a = st.slider("Artistic (Creative, Original)", 0.0, 1.0, 0.5)
        s = st.slider("Social (Helping, Teaching)", 0.0, 1.0, 0.5)
        e = st.slider("Enterprising (Persuading, Leading)", 0.0, 1.0, 0.5)
        c = st.slider("Conventional (Organizing, Clerical)", 0.0, 1.0, 0.5)

with col2:
    with st.container(border=True):
        st.subheader("Big Five Traits")
        o_score = st.slider("Openness to Experience", 0.0, 1.0, 0.5)
        c_score = st.slider("Conscientiousness (Discipline)", 0.0, 1.0, 0.5)
        e_score = st.slider("Extraversion (Social Energy)", 0.0, 1.0, 0.5)
        a_score = st.slider("Agreeableness (Cooperation)", 0.0, 1.0, 0.5)
        n_score = st.slider("Neuroticism (Stress Sensitivity)", 0.0, 1.0, 0.5)

# --- SECTION 2: READING ---
st.markdown("---")
st.header("Step 2: Cognitive Reading Assessment")
st.markdown("### Read the passage below and answer the questions that follow (HONESTLY, AS PER YOUR OWN PERSONALITY)")

st.markdown("""
<div class="passage-box">
During a college cultural fest, the organizing committee split into smaller groups to manage different parts of the event. 
One group spent most of their time quietly observing how people moved around the venue—why certain stalls drew larger crowds, 
why some activities became popular at specific hours, and what patterns explained these changes. 
Another group focused on the technical setup, dealing with sound systems, projectors, and registration devices. 
Whenever something stopped working, they immediately came together to test what had gone wrong and fix it before the next performance. 
The third group was mostly concerned with the look and feel of the event. They arranged decorations, adjusted lighting, 
designed banners, and made sure every booth looked appealing and easy to navigate. 
By the end of the day, even though everyone had been part of the same fest, each group felt connected to very different parts of the 
experience—observing patterns, solving problems, or shaping presentation.
</div>
""", unsafe_allow_html=True)

# --- SET 1 ---
st.subheader("Set 1")
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("<div class='question-card'><p class='quest-text'>Q1. I found myself focusing on patterns or behaviours, such as why some stalls became more crowded than others.</p></div>", unsafe_allow_html=True)
    q_pat1 = st.slider("Select 1 (Disagree) to 5 (Agree)", 1, 5, 3, key="q1")

with c2:
    st.markdown("<div class='question-card'><p class='quest-text'>Q2. I found myself focusing on technical issues or devices, imagining how I would fix them.</p></div>", unsafe_allow_html=True)
    q_prob1 = st.slider("Select 1 (Disagree) to 5 (Agree)", 1, 5, 3, key="q2")

with c3:
    st.markdown("<div class='question-card'><p class='quest-text'>Q3. I found myself focusing on the design, appearance, or arrangement of the event.</p></div>", unsafe_allow_html=True)
    q_mgmt1 = st.slider("Select 1 (Disagree) to 5 (Agree)", 1, 5, 3, key="q3")

# --- SET 2 ---
st.subheader("Set 2")
c4, c5, c6 = st.columns(3)

with c4:
    st.markdown("<div class='question-card'><p class='quest-text'>Q4. I enjoy understanding why something happens by observing behaviour or patterns over time.</p></div>", unsafe_allow_html=True)
    q_pat2 = st.slider("Select 1 (Disagree) to 5 (Agree)", 1, 5, 3, key="q4")

with c5:
    st.markdown("<div class='question-card'><p class='quest-text'>Q5. When something stops working, my first instinct is to explore the system and figure out how to fix it.</p></div>", unsafe_allow_html=True)
    q_prob2 = st.slider("Select 1 (Disagree) to 5 (Agree)", 1, 5, 3, key="q5")

with c6:
    st.markdown("<div class='question-card'><p class='quest-text'>Q6. I care a lot about how things look, and how people experience them visually or interactively.</p></div>", unsafe_allow_html=True)
    q_mgmt2 = st.slider("Select 1 (Disagree) to 5 (Agree)", 1, 5, 3, key="q6")

# --- SET 3 ---
st.markdown("---")
st.subheader("Set 3")
c7, c8 = st.columns(2)

with c7:
    with st.container(border=True):
        st.markdown("**Which activity feels the most satisfying to you?**")
        activity = st.radio("", [
            'Discovering hidden trends or logical patterns',
            'Fixing a broken system or solving a technical problem',
            'Designing or improving the visual and user experience'
        ], key="act")
        
        st.markdown("**If you were given a project in college, which task would you enjoy the most?**")
        proj_work = st.radio("", [
            'Analyzing data to understand behaviour or predict outcomes',
            'Building backend logic or solving programming/technical issues',
            'Designing user interfaces and ensuring smooth interaction'
        ], key="proj")

with c8:
    with st.container(border=True):
        st.markdown("**If you were part of the event described above, which team would you naturally join?**")
        team_role = st.radio("", [
            'Observation and analysis team',
            'Technical troubleshooting team',
            'Design and presentation team'
        ], key="team")
        
        st.markdown("**In a few sentences, explain which part of the event you personally noticed the most, and which you feel you would be most suited for in the event and why it stood out to you. Describe it in your own words, focusing on your thoughts and what you found meaningful.**")
        free_text = st.text_area("Your Answer:", height=100)

# --- PREDICTION WITH PERSISTENCE (SESSION STATE) ---
st.markdown("---")
if 'results' not in st.session_state:
    st.session_state.results = None

if st.button("🔮 ANALYZE & PREDICT CAREER"):
    if len(free_text) < 5:
        st.warning("Please provide a short reflection answer.")
    else:
        with st.spinner("Processing..."):
            inputs = {
                'R': r, 'I': i, 'A': a, 'S': s, 'E': e, 'C': c,
                'O': o_score, 'C2': c_score, 'E2': e_score, 'A2': a_score, 'N': n_score,
                'Qpattern1': q_pat1, 'Qpattern2': q_pat2,
                'Qprobsolve1': q_prob1, 'Qprobsolve2': q_prob2,
                'Qmgmt1': q_mgmt1, 'Qmgmt2': q_mgmt2,
                'chosenActivity': activity, 'chosenProjWork': proj_work, 'chosenTeam': team_role,
                'freeText': free_text
            }
            try:
                st.session_state.results = predictor.predict(inputs)
                st.session_state.inputs = inputs
            except Exception as e:
                st.error(f"Error: {e}")

# DISPLAY RESULTS IF AVAILABLE
if st.session_state.results:
    result = st.session_state.results
    rec = result['recommended_career']
    scores = result['confidence_scores']
    details = result['details']
    
    st.markdown(f"""
    <div class='results-card'>
        <h3 style='color:#6b7280; margin-bottom:0;'>Recommended Career:</h3>
        <h1 style='color:#2563eb; font-size: 50px; margin-top:10px;'>{rec}</h1>
        <p style='color:#4b5563;'>Match Confidence: <b>{scores[rec]:.1%}</b></p>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("📊 Confidence Analysis")
    st.bar_chart(scores)  # Graph 1

    st.subheader("🔎 Detailed Breakdown")
    breakdown_data = []
    for career, final_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        p_val = details['personality_model_probs'].get(career, 0)
        r_val = details['reading_model_probs'].get(career, 0)
        breakdown_data.append({
            "Career Path": career,
            "Personality Model": f"{p_val:.1%}",
            "Reading Model": f"{r_val:.1%}",
            "Final Average": f"{final_score:.1%}"
        })
    st.dataframe(pd.DataFrame(breakdown_data), use_container_width=True, hide_index=True)
    
    pdf_bytes = create_pdf_report("Candidate", rec, scores, st.session_state.inputs, details)
    st.download_button(
        label="📄 Download Detailed Professional Report (PDF)",
        data=pdf_bytes,
        file_name="Career_Assessment_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )
