# Job_Acceptance_Prediction_System
```

                    ┌────────────────────────────┐
                    │        Streamlit UI        │
                    │                            │
                    │  🏠 Home Page              │
                    │  🔮 Prediction Page        │
                    │  📊 Analysis Page          │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │   Session State Manager    │
                    │ (Navigation + Insert Flag) │
                    └────────────┬───────────────┘
                                 │
                                 ▼
        ┌────────────────────────────────────────────────┐
        │             APPLICATION LOGIC LAYER            │
        └────────────────────────────────────────────────┘
                                 │
        ┌────────────────────────┼────────────────────────┐
        ▼                        ▼                        ▼
┌──────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
│ Data Pipeline    │   │ ML Pipeline          │   │ Probability Engine   │
│                  │   │                      │   │                      │
│ load_data()      │   │ ML_model()           │   │ compute_probability()│
│ cleaning()       │──▶│ Encoding             │──▶│ scaler.transform()   │
│ feature_engg()   │   │ Scaling              │   │ model.predict_proba()│
└──────────────────┘   │ Model Training       │   └──────────────────────┘
                       │ (RandomForest)       │
                       └─────────┬────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │   Cached Resources Layer   │
                    │                            │
                    │  @st.cache_resource        │
                    │  @st.cache_data            │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │        Database Layer      │
                    │        (MySQL)             │
                    │                            │
                    │ Job_Placement_Details      │
                    │ - Candidate Data           │
                    │ - Final Score              │
                    │ - Probability Score        │
                    └────────────┬───────────────┘
                                 │
                                 ▼
                    ┌────────────────────────────┐
                    │        Analysis Layer      │
                    │                            │
                    │ SQL Queries                │
                    │ KPI Metrics                │
                    │ Plotly Charts              │
                    └────────────────────────────┘```
