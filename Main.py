import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")
from sqlalchemy import create_engine,text
import mysql.connector
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
import plotly.graph_objects as go



# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Job Acceptance Prediction System",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Job Acceptance Prediction System")

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

# Initialize session state
if "page" not in st.session_state:
    st.session_state.page = "home"
# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------
@st.cache_resource
def setup_database():
    engine = create_engine("mysql+mysqlconnector://root:0007@localhost")

    with engine.connect() as conn:
        conn.execute(text("CREATE DATABASE IF NOT EXISTS Job_Placement"))
        conn.commit()

    db_engine = create_engine("mysql+mysqlconnector://root:0007@localhost/Job_Placement")

    # Create table only once
    with db_engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS Job_Placement_Details(
                      Candidate_ID INT AUTO_INCREMENT PRIMARY KEY,
                      age_years INT,
                      gender VARCHAR (10),
                      ssc_percentage DECIMAL(10,6),
                      hsc_percentage DECIMAL(10,6),
                      degree_percentage DECIMAL(10,6),
                      degree_specialization VARCHAR(50),
                      technical_score DECIMAL(10,6),
                      aptitude_score DECIMAL(10,6),
                      communication_score DECIMAL(10,6),
                      skills_match_percentage DECIMAL(10,6),
                      certifications_count INT,
                      internship_experience VARCHAR(50),
                      years_of_experience INT,
                      career_switch_willingness VARCHAR(50),
                      relevant_experience VARCHAR(50),
                      previous_ctc_lpa DECIMAL(10,6),
                      expected_ctc_lpa DECIMAL(10,6),
                      company_tier VARCHAR(50),
                      job_role_match VARCHAR(50),
                      competition_level VARCHAR(50),
                      bond_requirement VARCHAR(50),
                      notice_period_days INT,
                      layoff_history VARCHAR(50),
                      employment_gap_months INT,
                      relocation_willingness VARCHAR(50),
                      status VARCHAR(50),
                      Experience_category VARCHAR(50),
                      academic_performance DECIMAL(10,6),
                      academic_performance_Band VARCHAR(50),
                      Skills_match_level VARCHAR(50),
                      Final_score DECIMAL(10,6),
                      Interview_performance_category VARCHAR(50),
                      Placement_probability_score DECIMAL(10,6)
                      )"""))
        conn.commit()
        return db_engine
db_engine = setup_database()
# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(
        r"D:\PROJECTS\Capstone_Project_3\Job_Acceptance_Prediction_System\HR_Job_Placement_Dataset.csv")
    return df


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def job_Placement_Data_Cleaning(df):

    job_df = df.copy()

    job_df.drop_duplicates(inplace=True)

    # Handling missing

    Missing_fill = {
    "relocation_willingness":"Willing",
    "layoff_history":"No",
    "career_switch_willingness":"Not Willing",
    "relevant_experience":"Not Willing",
    "job_role_match":"Matched"}
    
    for key, value in Missing_fill.items():
        job_df[key] = job_df[key].str.strip()
        job_df[key].fillna(value, inplace=True)

    Median_fill = ["ssc_percentage","hsc_percentage","notice_period_days","employment_gap_months"]
    for col in Median_fill:
        job_df[col].fillna(job_df[col].median(), inplace=True)

    # Correcting inconsistent categorical labels
    job_df['gender'] = job_df['gender'].str.strip().str.lower().replace({"male":"Male","female":"Female"})

    job_df['internship_experience'] = job_df['internship_experience'].str.strip().str.lower().replace({"yes":"Yes","no":"No"})

    job_df["relevant_experience"] = job_df["relevant_experience"].str.strip().replace({"Not Willing":"Not Relevant"})

    job_df['company_tier']=job_df['company_tier'].str.strip().str.lower().replace({"tier 1":"Tier_1","tier 2":"Tier_2","tier 3":"Tier_3"})

    job_df.drop_duplicates(inplace=True)

    Strip = ["degree_specialization","career_switch_willingness","job_role_match",
             "competition_level","bond_requirement","layoff_history","relocation_willingness","status"]
    for i in Strip:
        job_df[i] = job_df[i].str.strip()
        
    def Outlier_Detection(df, numerical_cols_clip,numerical_cols_remove):
        # Capping Outliers
        for col in numerical_cols_clip:
            Q1 = np.percentile(df[col], 25)
            Q3 = np.percentile(df[col], 75)
            
            IQR = Q3 - Q1
            lower_bound = Q1 - (1.5 * IQR)
            upper_bound = Q3 + (1.5 * IQR)
            
            df[col] = np.clip(df[col], lower_bound, upper_bound)
        # Removing Outliers    
        for col in numerical_cols_remove:
            Q1 = np.percentile(df[col], 25)
            Q3 = np.percentile(df[col], 75)
            
            IQR = Q3 - Q1
            lower_bound = Q1 - (1.5 * IQR)
            upper_bound = Q3 + (1.5 * IQR)
            
            df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
            
        return df
    Numerical_label_clip=['aptitude_score', 'communication_score', 'certifications_count', 
                          'previous_ctc_lpa','notice_period_days', 'expected_ctc_lpa','employment_gap_months']
    Numerical_label_remove=['ssc_percentage', 'hsc_percentage', 'degree_percentage']
    
    clean_job_df = Outlier_Detection(job_df,Numerical_label_clip,Numerical_label_remove)

    # Data Type Conversion
    Type_conversion = ["certifications_count","notice_period_days","employment_gap_months"]
    for col in Type_conversion:
        clean_job_df[col] = clean_job_df[col].astype("int")

    clean_job_df.reset_index(drop=True, inplace=True)

    # Feature Engineering

    clean_job_df['Experience_category'] = clean_job_df['years_of_experience'].apply(lambda x: "Senior" if x>3 else "Junior" if x>1 else "Fresher")

    clean_job_df["academic_performance"] = clean_job_df[["ssc_percentage","hsc_percentage","degree_percentage"]].mean(axis=1)

    clean_job_df['academic_performance_Band'] = clean_job_df['academic_performance'].apply(lambda x: "High" if x>80 else "Medium" if x>60 else "Low")

    clean_job_df['Skills_match_level'] = clean_job_df['skills_match_percentage'].apply(lambda x: "High" if x>85 else "Medium" if x>65 else "Low")

    clean_job_df["Final_score"] = clean_job_df[["technical_score","aptitude_score","communication_score"]].mean(axis=1)

    clean_job_df["Interview_performance_category"] = clean_job_df["Final_score"].apply(lambda x: "Good" if x>80 else "Moderate" if x>60 else "Low")
    
    return clean_job_df


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

def ML_model(Data):

    final_df = Data.copy()

    # Encoding
    final_df['gender'] = final_df['gender'].map({
    "Male":1,
    "Female":0
    })

    Yes_No = ["internship_experience","layoff_history"]
    for i in Yes_No:
        final_df[i] = final_df[i].map({
            "Yes":1,"No":0})
        
    High_medium_low = ["competition_level","academic_performance_Band","Skills_match_level"]
    for i in High_medium_low:
        final_df[i] = final_df[i].map({
            "High":3,"Medium":2,"Low":1})
    
    Willing_Not_Willing = ["career_switch_willingness","relocation_willingness"]
    for i in Willing_Not_Willing:
        final_df[i] = final_df[i].map({"Willing":1,"Not Willing":0})

    final_df = pd.get_dummies(
    final_df,
    columns=["degree_specialization"],
    drop_first=True,
    dtype=int)

    final_df['relevant_experience'] = final_df['relevant_experience'].map({
    "Not Relevant":0,
    "Relevant":1})

    final_df["company_tier"] = final_df["company_tier"].map({
    "Tier_1":3,
    "Tier_2":2,
    "Tier_3":1})

    final_df['job_role_match'] = final_df['job_role_match'].map({
    "Not Matched":0,
    "Matched":1})

    final_df['bond_requirement'] = final_df['bond_requirement'].map({
    "Not Required":0,
    "Required":1})

    final_df['status'] = final_df['status'].map({
    "Placed":1,
    "Not Placed":0})

    final_df['Experience_category'] = final_df['Experience_category'].map({
    "Senior":3,
    "Junior":2,
    "Fresher":1})

    final_df["Interview_performance_category"] = final_df["Interview_performance_category"].map({
    "Good":3,
    "Moderate":2,
    "Low":1})

    X = final_df.drop(columns=["age_years","gender","academic_performance_Band","Experience_category",
                               "Interview_performance_category","status","Skills_match_level"],axis=1)
    X_copy = X.copy()
    y = final_df["status"]
    y_copy = y.copy()

    # Save training columns
    model_columns = X.columns

    rus = RandomUnderSampler(random_state=42)
    X_under, y_under = rus.fit_resample(X,y)


    #train-Test-Split

    X_train,X_test,y_train,y_test = train_test_split(X_under,y_under,test_size=0.20,random_state=42)

    #scaling
    scaler = StandardScaler()

    num_cols = ['ssc_percentage', 'hsc_percentage','degree_percentage',
       'technical_score', 'aptitude_score', 'communication_score','certifications_count',
       'years_of_experience', 'previous_ctc_lpa', 'expected_ctc_lpa',"skills_match_percentage",
       'notice_period_days', 'employment_gap_months', 'academic_performance',
       'Final_score']

    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # ML Model
    model = RandomForestClassifier(
        n_estimators=55,max_depth=10,random_state=42)

    model.fit(X_train,y_train)

    return model, scaler, num_cols, model_columns,X_copy,y_copy
# --------------------------------------------------
# PIPELINE
# --------------------------------------------------

@st.cache_resource
def get_model_pipeline():
    raw_df = load_data()
    clean_df = job_Placement_Data_Cleaning(raw_df)
    model, scaler, num_cols, model_columns, X_copy, y_copy = ML_model(clean_df)

    return clean_df, model, scaler, num_cols, model_columns, X_copy, y_copy

# --------------------------------------------------
# PIPELINE (CACHED)
# --------------------------------------------------

clean_df, model, scaler, num_cols, model_columns, X_copy, y_copy = get_model_pipeline()

@st.cache_data
def compute_probability(clean_df, X_copy, _scaler, num_cols, _model):
    X_Prob = X_copy.copy()
    X_Prob[num_cols] = _scaler.transform(X_Prob[num_cols])
    y_pred_Prob = _model.predict_proba(X_Prob)
    Prob_df = pd.DataFrame(y_pred_Prob)

    clean_df = clean_df.copy()
    clean_df["Placement_probability_score"] = Prob_df[1] * 100

    return clean_df

clean_df = compute_probability(clean_df, X_copy, scaler, num_cols, model)

if "data_inserted" not in st.session_state:
    count = pd.read_sql("SELECT COUNT(*) AS cnt FROM Job_Placement_Details", db_engine).iloc[0,0]

    if count == 0:
        clean_df.to_sql("Job_Placement_Details", db_engine, if_exists="append", index=False)

    st.session_state.data_inserted = True

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if st.session_state.page == "home":

    st.markdown("""
<style>

/* 🔷 Apply KPI card style to buttons */
div.stButton > button {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;

    height: 75px;
    width: 200px;

    font-size: 22px;
    font-weight: bold;
    color: #1f77b4;
    border: none;
}
    div.stButton > button p {
    font-size: 22px !important;
    font-weight: bold!important;
}

/* 🔥 Hover effect same as KPI */
div.stButton > button:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
    color: #1f77b4;
}

/* Remove default focus outline */
div.stButton > button:focus {
    outline: none;
    box-shadow: none;
}

</style>
""", unsafe_allow_html=True)
    col1,col2,col3,col4 = st.columns(4)
    with col2:
        if st.button("🔎 Prediction"):
            st.session_state.page = "Prediction"
            st.rerun()
    with col3:        
        if st.button("📶 Analysis"):
            st.session_state.page = "Analysis"
            st.rerun()
    
    st.subheader("Dataset Overview")
    st.dataframe(clean_df)

    fig = px.pie(
        clean_df,
        names="status",
        title="Placement Distribution"
    )

    st.plotly_chart(fig)
# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif st.session_state.page == "Prediction":
    st.markdown("""
<style>

/* ================================
   🔷 SELECTBOX (st.selectbox)
================================ */

/* Main select container */
div[data-testid="stSelectbox"] > div {
    background-color: #f0f2f6;
    border-radius: 15px;
    padding: 6px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: 0.3s;
}

/* Hover effect */
div[data-testid="stSelectbox"] > div:hover {
    transform: translateY(-3px);
    box-shadow: 0px 8px 18px rgba(0,0,0,0.15);
}

/* Selected text */
div[data-testid="stSelectbox"] span {
    font-size: 16px;
    font-weight: 500;
    color: #1f77b4;
}

/* Dropdown arrow */
div[data-testid="stSelectbox"] svg {
    color: #1f77b4;
}


/* ================================
   🔷 NUMBER INPUT (st.number_input)
================================ */

/* Full number input container */
div[data-testid="stNumberInput"] > div {
    background-color: #f0f2f6;
    border-radius: 15px;
    padding: 6px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: 0.3s;
}

/* Hover effect */
div[data-testid="stNumberInput"] > div:hover {
    transform: translateY(-3px);
    box-shadow: 0px 8px 18px rgba(0,0,0,0.15);
}

/* Input field */
div[data-testid="stNumberInput"] span {
    background-color: transparent;
    border: none;
    font-size: 16px;
    font-weight: 500;
    color: #1f77b4;
}

/* Remove focus border */
div[data-testid="stNumberInput"] input:focus {
    outline: none;
    box-shadow: none;
}


/* ================================
   🔷 LABELS (only for these inputs)
================================ */

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    font-size: 15px !important;
    font-weight: bold !important;
    color: #333 !important;
}
/* 🔷 Apply KPI card style to buttons */
div.stButton > button {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;

    height: 50px;
    width: 195px;

    font-size: 22px;
    font-weight: bold;
    color: #1f77b4;
    border: none;
}
    div.stButton > button p {
    font-size: 15px !important;
    font-weight: bold!important;
}
/* 🔥 Hover effect same as KPI */
div.stButton > button:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
    color: #1f77b4;
}

/* Remove default focus outline */
div.stButton > button:focus {
    outline: none;
    box-shadow: none;
}               


</style>
""", unsafe_allow_html=True)

    st.subheader("👤 Candidate Placement Details")

    # age = st.number_input("Age",18,60)

    # gender = st.selectbox("Gender",["Male","Female"])

    ssc = st.number_input("SSC Percentage",0.0,100.0)

    hsc = st.number_input("HSC Percentage",0.0,100.0)

    degree = st.number_input("Degree Percentage",0.0,100.0)

    technical = st.number_input("Technical Score",0.0,100.0)

    aptitude = st.number_input("Aptitude Score",0.0,100.0)

    communication = st.number_input("Communication Score",0.0,100.0)

    skills_match= st.number_input("Skills Match Score",0.0,100.0)

    certifications_count = st.number_input("No.of Certifications Obtained",0,100)

    internship = st.selectbox("Internship Experience",["Yes","No"])

    experience = st.number_input("Years of Experience",0,50)

    career_switch_willingness = st.selectbox("Career Switch Willingness",["Willing","Not Willing"])
    
    relevant_experience = st.selectbox("Relevant Experience",["Relevant","Not Relevant"])

    previous_ctc = st.number_input("Previous CTC (LPA)",0.0,50.0)

    expected_ctc = st.number_input("Expected CTC (LPA)",0.0,50.0)

    company_tier = st.selectbox("Company Tier",["Tier_1","Tier_2","Tier_3"])

    competition_level = st.selectbox("Competition Level",["Low","Medium","High"])

    bond_requirement = st.selectbox("Bond Requirement",["Required","Not Required"])

    notice_period_days = st.number_input("Notice Period Days",0,100)

    layoff_history = st.selectbox("Layoff History",["Yes","No"])

    employment_gap_months = st.number_input("Career Gap Months",0,20)

    relocation_willingness = st.selectbox("Relocation Willingness",["Willing","Not Willing"])
    
    degree_specialization = st.selectbox("Degree Specialization",["Others","Electronics","Information Technology","Computer Science","Mechanical"])

# --------------------------------------------------
# MODEL PREDICTION FOR NEW USERS
# --------------------------------------------------

    if st.button("🔎 Predict"):
        
        academic_performance = np.mean([ssc,hsc,degree])
        final_score = np.mean([technical,aptitude,communication])
        
        input_df = pd.DataFrame({

        "ssc_percentage":[ssc],
        "hsc_percentage":[hsc],
        "degree_percentage":[degree],
        "technical_score":[technical],
        "aptitude_score":[aptitude],
        "communication_score":[communication],
        "skills_match_percentage":[skills_match],
        "certifications_count":[certifications_count],
        "internship_experience":[1 if internship=="Yes" else 0],
        "years_of_experience":[experience],
        "career_switch_willingness":[1 if career_switch_willingness=="Willing" else 0],
        "relevant_experience":[1 if relevant_experience=="Relevant" else 0],
        "previous_ctc_lpa":[previous_ctc],
        "expected_ctc_lpa":[expected_ctc],
        "company_tier":[3 if company_tier=="Tier_1" else 2 if company_tier=="Tier_2" else 1],
        "competition_level":[3 if competition_level=="High" else 2 if competition_level=="Medium" else 1],
        "bond_requirement":[1 if bond_requirement=="Required" else 0],
        "notice_period_days":[notice_period_days],
        "layoff_history":[1 if layoff_history=="Yes" else 0],
        "employment_gap_months":[employment_gap_months],
        "relocation_willingness":[1 if relocation_willingness=="Willing" else 0],
        "academic_performance":[academic_performance],
        "Final_score":[final_score]
        })
        # Degree specialization encoding
        input_df["degree_specialization_Electronics"] = 1 if degree_specialization=="Electronics" else 0
        input_df["degree_specialization_Information Technology"] = 1 if degree_specialization=="Information Technology" else 0
        input_df["degree_specialization_Mechanical"] = 1 if degree_specialization=="Mechanical" else 0
        input_df["degree_specialization_Others"] = 1 if degree_specialization=="Others" else 0

        # Align columns with training
        input_df = input_df.reindex(columns=model_columns, fill_value=0)

        # Scaling
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        st.subheader(f"📊 Probability of Acceptance: {probability*100:.2f}%")
        if prediction == 1:
            st.success("✅ Candidate is likely to ACCEPT the job")
        else:
            st.error("❌ Candidate is NOT likely to accept the job")
    if st.button("⬅ Back to Dashboard"):
        st.session_state.page = "home"
        st.rerun() 

elif st.session_state.page == "Analysis":

    # your KPI queries
    Total_Candidates = pd.read_sql("select count(*) as Total_Candidates from job_placement_details;",db_engine).iloc[0,0]
    Placement_Rate =round(pd.read_sql("""SELECT COUNT(CASE WHEN status='Placed' THEN 1 END) * 100.0 / COUNT(*) AS placement_rate
                        FROM Job_Placement_Details;""",db_engine),2).iloc[0,0]
    Offer_Dropout_Rate = round(pd.read_sql("""SELECT 
                                   COUNT(CASE WHEN status='Not Placed' THEN 1 END) * 100.0 / COUNT(*) AS Offer_Dropout_Rate
                                   FROM Job_Placement_Details;""",db_engine),2).iloc[0,0]
    Skills_Match = round(pd.read_sql("select avg(skills_match_percentage) from Job_Placement_Details ;",db_engine),2).iloc[0,0]
    Interview_Score =  round(pd.read_sql("select avg(Final_score) from Job_Placement_Details;",db_engine),2).iloc[0,0]
    High_Risk_Candidate  = round(pd.read_sql("""SELECT 
                       COUNT(CASE WHEN Interview_performance_category='Low' THEN 1 END) * 100.0 / COUNT(*) AS High_Risk_Candidate_Percentage
                       FROM Job_Placement_Details;""",db_engine),2).iloc[0,0]
    st.header("👩🏻‍💻 Job Placement Dashboard 📶")
    
    # CSS Styling
    
    st.markdown("""
<style>
.kpi-card {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;
}

.kpi-card:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
}

.kpi-title {
    font-size:14px;
    color:#555;
}
.kpi-value {
    font-size:32px;
    font-weight:bold;
    color:red;
}
                /* Main select container */
div[data-testid="stSelectbox"] > div {
    background-color: #f0f2f6;
    border-radius: 15px;
    padding: 6px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: 0.3s;
}

/* Hover effect */
div[data-testid="stSelectbox"] > div:hover {
    transform: translateY(-3px);
    box-shadow: 0px 8px 18px rgba(0,0,0,0.15);
}

/* Selected text */
div[data-testid="stSelectbox"] span {
    font-size: 16px;
    font-weight: 500;
    color: #1f77b4;
}

/* Dropdown arrow */
div[data-testid="stSelectbox"] svg {
    color: #1f77b4;
}

/* 🔷 Apply KPI card style to buttons */
div.stButton > button {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;

    height: 50px;
    width: 195px;

    font-size: 22px;
    font-weight: bold;
    color: #1f77b4;
    border: none;
}
    div.stButton > button p {
    font-size: 15px !important;
    font-weight: bold!important;
}
/* 🔥 Hover effect same as KPI */
div.stButton > button:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
    color: #1f77b4;
}

/* Remove default focus outline */
div.stButton > button:focus {
    outline: none;
    box-shadow: none;
}               
</style>
""", unsafe_allow_html=True)
    
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    
    with c1:
        st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">🙋🏻‍♂️ Total Candidates</div>
        <div class="kpi-value">{Total_Candidates}</div>
    </div>
    """, unsafe_allow_html=True)
        
    with c2:
        st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">📈 Placement Rate</div>
        <div class="kpi-value">{Placement_Rate}%</div>
    </div>
    """, unsafe_allow_html=True)
        
    with c3:
        st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">📉 Offer Dropout Rate</div>
        <div class="kpi-value">{Offer_Dropout_Rate}%</div>
    </div>
    """, unsafe_allow_html=True)
        
    with c4:
        st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">⚔️ Skills Match Percentage</div>
        <div class="kpi-value">{Skills_Match}%</div>
    </div>
    """, unsafe_allow_html=True)
        
    with c5:
        st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">📑 Average Interview Score</div>
        <div class="kpi-value">{Interview_Score}%</div>
    </div>
    """, unsafe_allow_html=True)
        
    with c6:
        st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">🚨 High Risk Candidate</div>
        <div class="kpi-value">{High_Risk_Candidate}%</div>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards code here

    topic = st.selectbox(
        "Select Analysis",
        [
            "Select Analysis",
            "Candidate Performance Analysis",
            "Placement & Acceptance Analysis",
            "Interview & Evaluation Analysis"
        ])

    if topic == "Candidate Performance Analysis":
        st.session_state.page = "Candidate Performance Analysis"
        st.rerun()

    elif topic == "Placement & Acceptance Analysis":
        st.session_state.page = "Placement & Acceptance Analysis"
        st.rerun()

    elif topic == "Interview & Evaluation Analysis":
        st.session_state.page = "Interview & Evaluation Analysis"
        st.rerun()

    if st.button("⬅ Back to Dashboard"):
        st.session_state.page = "home"
        st.rerun()
# --------------------------------------------------
# Candidate Performance Analysis
# --------------------------------------------------
elif st.session_state.page == "Candidate Performance Analysis":
    st.markdown("""
<style>
/* Main select container */
div[data-testid="stSelectbox"] > div {
    background-color: #f0f2f6;
    border-radius: 15px;
    padding: 6px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: 0.3s;
}

/* Hover effect */
div[data-testid="stSelectbox"] > div:hover {
    transform: translateY(-3px);
    box-shadow: 0px 8px 18px rgba(0,0,0,0.15);
}

/* Selected text */
div[data-testid="stSelectbox"] span {
    font-size: 16px;
    font-weight: 500;
    color: #1f77b4;
}

/* Dropdown arrow */
div[data-testid="stSelectbox"] svg {
    color: #1f77b4;
}

/* 🔷 Apply KPI card style to buttons */
div.stButton > button {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;

    height: 50px;
    width: 195px;

    font-size: 22px;
    font-weight: bold;
    color: #1f77b4;
    border: none;
}
    div.stButton > button p {
    font-size: 15px !important;
    font-weight: bold!important;
}
/* 🔥 Hover effect same as KPI */
div.stButton > button:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
    color: #1f77b4;
}

/* Remove default focus outline */
div.stButton > button:focus {
    outline: none;
    box-shadow: none;
}               

</style>
""", unsafe_allow_html=True)

    st.title("Candidate Performance Analysis")

    topic = st.selectbox(
            "Select Analysis",
            [
                "Select Analysis",
                "Academic scores vs placement outcome",
                "Skills match vs interview performance",
                "Certification impact on job acceptance"
                ])
    if  topic == "Academic scores vs placement outcome":
            
        query1 = """
            select avg(Final_score) as avg_score,count(*) as total , Interview_performance_category, status from Job_Placement_Details
            where status='Placed' group by Interview_performance_category,status order by total;
            """
        query2 ="""select avg(Final_score) as avg_score,count(*) as total , Interview_performance_category, status from Job_Placement_Details
            where status='Not Placed' group by Interview_performance_category,status order by total;
            """   
        options = ["Placed", "Not Placed"]
        selection = st.pills("Placement", options, selection_mode="single",default="Placed")
        if selection == "Placed":
            df = pd.read_sql(query1, db_engine)
            st.dataframe(df, use_container_width=True)
            fig = go.Figure(data=[go.Pie(labels=df["Interview_performance_category"], values=df["total"], pull=[0.1, 0, 0, 0])])
            fig.update_layout(title=dict(text="Interview Score vs Placement Probability",x=0.5, xanchor="center"),title_font=dict(size=25),
                          width=600,     # increase width
                          height=500,
                          hoverlabel=dict(
                              bgcolor="#9325FB",   # Background color
                              font_size=14,
                              font_color="white"))  # increase height
            st.plotly_chart(fig, use_container_width=True)
        if selection == "Not Placed":
            df = pd.read_sql(query2, db_engine)
            st.dataframe(df, use_container_width=True)
            fig = go.Figure(data=[go.Pie(labels=df["Interview_performance_category"], values=df["total"], pull=[0.1, 0, 0, 0])])
            fig.update_layout(title=dict(text="Interview Score vs Placement Probability",x=0.5, xanchor="center"),title_font=dict(size=25),
                          width=600,     # increase width
                          height=500,
                          hoverlabel=dict(
                              bgcolor="#9325FB",   # Background color
                              font_size=14,
                              font_color="white"))  # increase height
            st.plotly_chart(fig, use_container_width=True)
            
    if topic == "Skills match vs interview performance":
        query1 = """
            select avg(Final_score) as avg_score,count(*) as total , 
            Interview_performance_category, status from Job_Placement_Details
            where status='Placed'
            group by Interview_performance_category,status order by total;
            """
        query2 = """
            select avg(Final_score) as avg_score,count(*) as total , 
            Interview_performance_category, status from Job_Placement_Details
            where status='Not Placed'
            group by Interview_performance_category,status order by total;
            """
        options = ["Placed", "Not Placed"]
        selection = st.pills("Placement", options, selection_mode="single",default="Placed")
        if selection == "Placed":    
            df = pd.read_sql(query1, db_engine)
            st.dataframe(df, use_container_width=True)
            fig1 = px.bar(data_frame=df,x="Interview_performance_category",y="total",title="Skills Match vs Interview Performance",color="Interview_performance_category")
            fig1.update_layout(title_x=0.35,title_font=dict(size=30),
                          width=500,     # increase width
                          height=800  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
            st.plotly_chart(fig1, use_container_width=True)
        if selection == "Not Placed":    
            df = pd.read_sql(query2, db_engine)
            st.dataframe(df, use_container_width=True)
            fig1 = px.bar(data_frame=df,x="Interview_performance_category",y="total",title="Skills Match vs Interview Performance",color="Interview_performance_category")
            fig1.update_layout(title_x=0.35,title_font=dict(size=30),
                          width=500,     # increase width
                          height=800  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
            st.plotly_chart(fig1, use_container_width=True)
            
    if topic == "Certification impact on job acceptance":
        query ="""SELECT status,
            ROUND(AVG(certifications_count)) AS Avg_certificate_count
            FROM Job_Placement_Details
            GROUP BY status;"""
                
        df = pd.read_sql(query, db_engine)
        st.dataframe(df, use_container_width=True)
        fig = px.pie(data_frame=df,names="status",values="Avg_certificate_count",
                                        title= "Certification impact on job acceptance")
                
        fig.update_layout(title_x=0.25,title_font=dict(size=30),
                          width=500,     # increase width
                          height=550  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
        st.plotly_chart(fig,use_container_width=True)
    if st.button("⬅ Back to Dashboard"):
        st.session_state.page = "Analysis"
        st.rerun()
# --------------------------------------------------
# Placement & Acceptance Analysis
# --------------------------------------------------
elif st.session_state.page == "Placement & Acceptance Analysis":
    st.markdown("""
<style>
/* Main select container */
div[data-testid="stSelectbox"] > div {
    background-color: #f0f2f6;
    border-radius: 15px;
    padding: 6px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: 0.3s;
}

/* Hover effect */
div[data-testid="stSelectbox"] > div:hover {
    transform: translateY(-3px);
    box-shadow: 0px 8px 18px rgba(0,0,0,0.15);
}

/* Selected text */
div[data-testid="stSelectbox"] span {
    font-size: 16px;
    font-weight: 500;
    color: #1f77b4;
}

/* Dropdown arrow */
div[data-testid="stSelectbox"] svg {
    color: #1f77b4;
}

/* 🔷 Apply KPI card style to buttons */
div.stButton > button {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;

    height: 50px;
    width: 195px;

    font-size: 22px;
    font-weight: bold;
    color: #1f77b4;
    border: none;
}
    div.stButton > button p {
    font-size: 15px !important;
    font-weight: bold!important;
}
/* 🔥 Hover effect same as KPI */
div.stButton > button:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
    color: #1f77b4;
}

/* Remove default focus outline */
div.stButton > button:focus {
    outline: none;
    box-shadow: none;
}               

</style>
""", unsafe_allow_html=True)

    st.title("Placement & Acceptance Analysis")
    topic = st.selectbox(
            "Select Analysis",
            [
                "Select Analysis",
                "Acceptance rate by company tier",
                "Experience vs placement success",
                ])
    if  topic == "Acceptance rate by company tier":
            
        query = """
            select company_tier, COUNT(CASE WHEN status='Placed' THEN 1 END) * 100.0 / COUNT(*) AS Acceptance_rate
            FROM Job_Placement_Details group by company_tier
            """
            
        df = pd.read_sql(query, db_engine)
        st.dataframe(df, use_container_width=True)
        fig = px.pie(data_frame=df,names="company_tier",values="Acceptance_rate",
                                        title= "Acceptance Rate by Company Tier")
                
        fig.update_layout(title_x=0.3,title_font=dict(size=30),
                          width=500,     # increase width
                          height=550  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
        st.plotly_chart(fig, use_container_width=True)
            
    if topic == "Experience vs placement success":
        query = """
            select years_of_experience, COUNT(CASE WHEN status='Placed' THEN 1 END) * 100.0 / COUNT(*) AS placement_success
            FROM Job_Placement_Details group by years_of_experience order by placement_success;
            """
            
        df = pd.read_sql(query, db_engine)
        st.dataframe(df, use_container_width=True)
        fig1 = px.bar(data_frame=df,x="years_of_experience",y="placement_success",title="Experience vs Placement Success")
        fig1.update_layout(title_x=0.35,title_font=dict(size=40),
                          width=500,     # increase width
                          height=800  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
        st.plotly_chart(fig1, use_container_width=True)
    if st.button("⬅ Back to Dashboard"):
        st.session_state.page = "Analysis"
        st.rerun()   
# --------------------------------------------------
# Interview & Evaluation Analysis
# --------------------------------------------------
elif st.session_state.page == "Interview & Evaluation Analysis":
    st.markdown("""
<style>
/* Main select container */
div[data-testid="stSelectbox"] > div {
    background-color: #f0f2f6;
    border-radius: 15px;
    padding: 6px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: 0.3s;
}

/* Hover effect */
div[data-testid="stSelectbox"] > div:hover {
    transform: translateY(-3px);
    box-shadow: 0px 8px 18px rgba(0,0,0,0.15);
}

/* Selected text */
div[data-testid="stSelectbox"] span {
    font-size: 16px;
    font-weight: 500;
    color: #1f77b4;
}

/* Dropdown arrow */
div[data-testid="stSelectbox"] svg {
    color: #1f77b4;
}

/* 🔷 Apply KPI card style to buttons */
div.stButton > button {
    background-color: #f0f2f6;
    padding: 25px;
    border-radius: 25px;
    text-align: center;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    transition: all 0.3s ease;

    height: 50px;
    width: 195px;

    font-size: 22px;
    font-weight: bold;
    color: #1f77b4;
    border: none;
}
    div.stButton > button p {
    font-size: 15px !important;
    font-weight: bold!important;
}
/* 🔥 Hover effect same as KPI */
div.stButton > button:hover {
    transform: translateY(-8px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.2);
    background-color: #e8f0fe;
    color: #1f77b4;
}

/* Remove default focus outline */
div.stButton > button:focus {
    outline: none;
    box-shadow: none;
}               
</style>
""", unsafe_allow_html=True)

    st.title("Interview & Evaluation Analysis")

    topic = st.selectbox(
            "Select Analysis",
            [
                "Select Analysis",
                "Interview score vs placement probability",
                "Employability test score analysis",
                ])
    if  topic == "Interview score vs placement probability":
            
        query = """
           select Placement_probability_score,Final_score,Interview_performance_category
            FROM Job_Placement_Details ;
            """
        
        df = pd.read_sql(query, db_engine)
        st.dataframe(df, use_container_width=True)

        fig1 = go.Figure(data=[go.Pie(labels=df["Interview_performance_category"], values=df["Placement_probability_score"], pull=[0.1, 0, 0, 0],hoverinfo="skip" )])
        fig1.update_layout(title=dict(text="Interview Score vs Placement Probability",x=0.4, xanchor="center"),title_font=dict(size=25),
                          width=600,     # increase width
                          height=500)  # increase height
        st.plotly_chart(fig1,use_container_width=True)
            
    if topic == "Employability test score analysis":
        query1 = """
            SELECT Final_score,status,Interview_performance_category
            FROM Job_Placement_Details
            where status='Placed';
            """
        query2 = """
            SELECT Final_score,status,Interview_performance_category
            FROM Job_Placement_Details
            where status='Not Placed';
            """
        options = ["Placed", "Not Placed"]
        selection = st.pills("Placement", options, selection_mode="single",default="Placed")
        if selection == "Placed":
            df = pd.read_sql(query1, db_engine)
            st.dataframe(df, use_container_width=True)
            fig1 = px.bar(data_frame=df,x="Interview_performance_category",y="Final_score",title="Employability Test Score Analysis",color="Interview_performance_category")
            fig1.update_layout(title_x=0.4,title_font=dict(size=30),
                          width=500,     # increase width
                          height=800  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
            st.plotly_chart(fig1, use_container_width=True)
        else:
            df = pd.read_sql(query2, db_engine)
            st.dataframe(df, use_container_width=True)
            fig1 = px.bar(data_frame=df,x="Interview_performance_category",y="Final_score",title="Employability Test Score Analysis",color="Interview_performance_category")
            fig1.update_layout(title_x=0.4,title_font=dict(size=30),
                          width=500,     # increase width
                          height=800  ,    # increase height
                              hoverlabel=dict(
                              bgcolor="#5EFABE",
                              font_size=14,
                              font_color="black"))
            st.plotly_chart(fig1, use_container_width=True)
    if st.button("⬅ Back to Dashboard"):
        st.session_state.page = "Analysis"
        st.rerun()    
            