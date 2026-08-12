import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as ob
import os
import json
from datetime import datetime
import joblib

# Import custom modules
from preprocessing import (
    clean_data, preprocess_new_input, 
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COL
)
from model import load_model, evaluate_model
from utils import (
    get_retention_recommendations, log_prediction_history, generate_pdf_report
)

# Page configuration
st.set_page_config(
    page_title="Telecom Customer Churn Prediction System",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS for rich aesthetics (professional blue-white theme)
st.markdown("""
<style>
    /* Styling for cards */
    .metric-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 5px solid #1e3a8a;
        margin-bottom: 20px;
    }
    .metric-title {
        font-size: 14px;
        color: #6b7280;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 28px;
        color: #1e3a8a;
        font-weight: 700;
    }
    .metric-delta {
        font-size: 12px;
        margin-top: 5px;
    }
    /* Churn status card styling */
    .prediction-card-yes {
        background-color: #fef2f2;
        padding: 25px;
        border-radius: 12px;
        border: 2px solid #fee2e2;
        border-left: 8px solid #dc2626;
        text-align: center;
    }
    .prediction-card-no {
        background-color: #f0fdf4;
        padding: 25px;
        border-radius: 12px;
        border: 2px solid #dcfce7;
        border-left: 8px solid #16a34a;
        text-align: center;
    }
    /* Risk levels */
    .risk-high {
        color: #dc2626;
        font-weight: 800;
        font-size: 20px;
    }
    .risk-medium {
        color: #d97706;
        font-weight: 800;
        font-size: 20px;
    }
    .risk-low {
        color: #16a34a;
        font-weight: 800;
        font-size: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load data
@st.cache_data
def load_and_clean_dataset(path="dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    cleaned_df = clean_data(df)
    return df, cleaned_df

# Helper function to load models and pipelines
def load_ml_assets():
    try:
        best_model = load_model("models/best_model.joblib")
        pipeline = joblib.load("models/preprocessing_pipeline.joblib")
        
        # Load best model details
        with open("models/best_model_details.json", "r") as f:
            best_details = json.load(f)
            
        # Load comparison metrics
        with open("models/model_comparison.json", "r") as f:
            comparison_metrics = json.load(f)
            
        # Load feature names
        with open("models/feature_names.json", "r") as f:
            feature_names = json.load(f)
            
        return best_model, pipeline, best_details, comparison_metrics, feature_names
    except Exception as e:
        return None, None, None, None, None

# Sidebar layout
st.sidebar.markdown("<h2 style='text-align: center; color: #1e3a8a;'>📞 Churn Predictor</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; font-size: 12px; color: #6b7280;'>v1.0.0 | Enterprise Edition</p>", unsafe_allow_html=True)
st.sidebar.markdown("---", unsafe_allow_html=True)

# Navigation menu
menu_option = st.sidebar.radio(
    "Navigation Menu",
    ["🏠 Home", "📊 Dataset Analysis", "📈 Data Visualization", "⚙️ Model Training", "🔮 Customer Prediction", "📋 Reports", "ℹ️ About"]
)

# Load data and assets
raw_df, clean_df = load_and_clean_dataset()
best_model, pipeline, best_details, comparison_metrics, feature_names = load_ml_assets()

# ----------------- PAGE 1: HOME -----------------
if menu_option == "🏠 Home":
    st.markdown("<h1 style='color: #1e3a8a;'>Telecom Customer Churn Prediction System</h1>", unsafe_allow_html=True)
    st.markdown("### Executive Dashboard Overview")
    st.markdown("Predict customer churn using state-of-the-art machine learning models. Analyze demographics, payment methods, contract configurations, and identify risk retention strategies instantly.")
    
    if clean_df is not None:
        # Calculate statistics
        total_customers = len(clean_df)
        churned_customers = clean_df[TARGET_COL].sum()
        churn_rate = (churned_customers / total_customers) * 100
        avg_monthly = clean_df['MonthlyCharges'].mean()
        avg_tenure = clean_df['tenure'].mean()
        
        # KPI Cards in Columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Active Customers</div>
                <div class="metric-value">{total_customers:,}</div>
                <div class="metric-delta" style="color: #16a34a;">👤 Customer Base Size</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #dc2626;">
                <div class="metric-title">Average Churn Rate</div>
                <div class="metric-value">{churn_rate:.2f}%</div>
                <div class="metric-delta" style="color: #dc2626;">🚨 Historical Leaver Rate</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #2563eb;">
                <div class="metric-title">Avg Monthly Charges</div>
                <div class="metric-value">${avg_monthly:.2f}</div>
                <div class="metric-delta" style="color: #2563eb;">💳 Avg Revenue Per User</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #10b981;">
                <div class="metric-title">Average Tenure</div>
                <div class="metric-value">{avg_tenure:.1f} mos</div>
                <div class="metric-delta" style="color: #10b981;">⏳ Customer Lifetime Duration</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Summary Row with Charts
        st.markdown("### Churn Distribution Summary")
        col_c1, col_c2 = st.columns([1, 1])
        
        with col_c1:
            # Pie Chart of Churn Status
            pie_data = clean_df[TARGET_COL].value_counts().reset_index()
            pie_data.columns = ['Status', 'Count']
            pie_data['Status'] = pie_data['Status'].map({1: 'Churned', 0: 'Retained'})
            
            fig_pie = px.pie(
                pie_data, 
                values='Count', 
                names='Status', 
                title='Customer Status Breakup',
                color='Status',
                color_discrete_map={'Retained': '#3b82f6', 'Churned': '#ef4444'},
                hole=0.4
            )
            fig_pie.update_layout(height=350)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col_c2:
            # Contract Type vs Churn Count Bar Chart
            contract_data = raw_df.groupby(['Contract', 'Churn']).size().reset_index(name='Count')
            fig_contract = px.bar(
                contract_data,
                x='Contract',
                y='Count',
                color='Churn',
                title='Churn Count by Contract Type',
                color_discrete_map={'No': '#3b82f6', 'Yes': '#ef4444'},
                barmode='group'
            )
            fig_contract.update_layout(height=350)
            st.plotly_chart(fig_contract, use_container_width=True)
            
        # Model details banner
        if best_details is not None:
            st.success(f"🤖 **Active Model:** {best_details['name']} is currently loaded with an F1-Score of {best_details['metrics']['f1']:.2%}. Ready for predictions!")
        else:
            st.warning("⚠️ **No model loaded!** Please visit the **Model Training** page to download the dataset, train models, and select the best one.")
            
    else:
        st.info("👋 **Welcome to the Telecom Customer Churn System!** The dataset has not been initialized. Please head over to the **Model Training** page and click 'Train Models' to download the IBM Telco Churn dataset and run the training pipeline automatically.")

# ----------------- PAGE 2: DATASET ANALYSIS -----------------
elif menu_option == "📊 Dataset Analysis":
    st.markdown("<h1 style='color: #1e3a8a;'>Dataset Overview & Analysis</h1>", unsafe_allow_html=True)
    
    if raw_df is not None:
        st.markdown("### Raw Telecom Dataset Preview")
        st.write(raw_df.head(10))
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Feature Variable Summaries")
            info_df = pd.DataFrame({
                'Data Type': raw_df.dtypes.astype(str),
                'Non-Null Count': raw_df.count(),
                'Null Values': raw_df.isnull().sum(),
                'Unique Values': raw_df.nunique()
            })
            st.dataframe(info_df, use_container_width=True)
            
        with col2:
            st.markdown("### Missing Value & Outlier Analysis")
            # Analyze space characters in TotalCharges
            blank_count = (raw_df['TotalCharges'].astype(str).str.strip() == '').sum()
            st.info(f"🔍 **Analysis Findings:**")
            st.write(f"- Total Rows: **{len(raw_df)}**")
            st.write(f"- Total Columns: **{len(raw_df.columns)}**")
            st.write(f"- Blank strings found in `TotalCharges` column: **{blank_count}** (corresponds to brand new customers with tenure = 0)")
            st.write(f"- The automated pipeline handles these by coercing `TotalCharges` to float, assigning `0.0` for tenure = 0, and filling any other missing elements with the median.")
            
            # Simple stats description
            st.markdown("### Numerical Columns Metrics")
            st.write(raw_df.describe())
    else:
        st.warning("⚠️ Dataset file not found. Run model training first to download it.")

# ----------------- PAGE 3: DATA VISUALIZATION -----------------
elif menu_option == "📈 Data Visualization":
    st.markdown("<h1 style='color: #1e3a8a;'>Interactive Exploratory Data Analysis</h1>", unsafe_allow_html=True)
    
    if clean_df is not None:
        viz_option = st.selectbox(
            "Select Visualization Chart",
            [
                "Monthly Charges Distribution",
                "Tenure Analysis vs Churn",
                "Churn Rates by Categorical Variables",
                "Payment Method Correlation with Churn",
                "Numerical Features Correlation Heatmap"
            ]
        )
        
        if viz_option == "Monthly Charges Distribution":
            fig = px.histogram(
                clean_df,
                x="MonthlyCharges",
                color=TARGET_COL,
                color_discrete_map={0: '#3b82f6', 1: '#ef4444'},
                marginal="box",
                title="Distribution of Monthly Charges grouped by Churn Status",
                labels={TARGET_COL: "Churn (1=Yes, 0=No)"},
                barmode="overlay",
                opacity=0.7
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Tenure Analysis vs Churn":
            col_t1, col_t2 = st.columns([2, 1])
            with col_t1:
                # Tenure histogram
                fig = px.histogram(
                    clean_df,
                    x="tenure",
                    color=TARGET_COL,
                    color_discrete_map={0: '#3b82f6', 1: '#ef4444'},
                    marginal="box",
                    title="Distribution of Customer Tenure (Months) grouped by Churn Status",
                    labels={TARGET_COL: "Churn (1=Yes, 0=No)"},
                    barmode="overlay",
                    opacity=0.7,
                    nbins=40
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
            with col_t2:
                # Group tenure in bins
                bins = [0, 12, 24, 36, 48, 60, 72]
                labels = ['0-1 yr', '1-2 yrs', '2-3 yrs', '3-4 yrs', '4-5 yrs', '5+ yrs']
                clean_df['Tenure Cohort'] = pd.cut(clean_df['tenure'], bins=bins, labels=labels, include_lowest=True)
                cohort_churn = clean_df.groupby('Tenure Cohort', observed=False)[TARGET_COL].mean().reset_index()
                cohort_churn['Churn Rate (%)'] = cohort_churn[TARGET_COL] * 100
                
                fig_cohort = px.bar(
                    cohort_churn,
                    x='Tenure Cohort',
                    y='Churn Rate (%)',
                    title='Average Churn Rate by Tenure Cohort',
                    color='Churn Rate (%)',
                    color_continuous_scale=px.colors.sequential.Reds
                )
                fig_cohort.update_layout(height=500)
                st.plotly_chart(fig_cohort, use_container_width=True)
                
        elif viz_option == "Churn Rates by Categorical Variables":
            cat_var = st.selectbox("Select Categorical Feature to analyze Churn", CATEGORICAL_FEATURES)
            cat_churn = raw_df.groupby([cat_var, 'Churn']).size().reset_index(name='Count')
            
            fig = px.bar(
                cat_churn,
                x=cat_var,
                y='Count',
                color='Churn',
                title=f"Churn Distribution by {cat_var}",
                color_discrete_map={'No': '#3b82f6', 'Yes': '#ef4444'},
                barmode='group'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Payment Method Correlation with Churn":
            pay_churn = raw_df.groupby(['PaymentMethod', 'Churn']).size().reset_index(name='Count')
            fig = px.bar(
                pay_churn,
                y='PaymentMethod',
                x='Count',
                color='Churn',
                title="Churn Count by Payment Method",
                color_discrete_map={'No': '#3b82f6', 'Yes': '#ef4444'},
                barmode='stack',
                orientation='h'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_option == "Numerical Features Correlation Heatmap":
            corr = clean_df[NUMERICAL_FEATURES + [TARGET_COL]].corr()
            fig = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale='RdBu_r',
                title="Correlation Heatmap (Numerical Features & Churn Target)",
                zmin=-1,
                zmax=1
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
    else:
        st.warning("⚠️ Dataset file not found. Run model training first to download it.")

# ----------------- PAGE 4: MODEL TRAINING -----------------
elif menu_option == "⚙️ Model Training":
    st.markdown("<h1 style='color: #1e3a8a;'>Machine Learning Model Arena</h1>", unsafe_allow_html=True)
    st.markdown("Train five classifications models concurrently and evaluate their performance metrics. The system will select the model with the highest F1-Score.")
    
    # Check if there is training execution in progress
    if st.button("🚀 Train & Optimize Models Now", type="primary"):
        with st.spinner("Executing training pipeline (downloading, cleaning, splits, cross-evals)..."):
            # We can run train_model.py as a script via python command, or import and call it.
            # Importing and calling it inside a separate subprocess is clean, or we can just import main from train_model.
            try:
                import subprocess
                # Run the train_model.py script to execute all steps
                res = subprocess.run(["python", "train_model.py"], capture_output=True, text=True, check=True)
                st.success("🎉 Models trained successfully!")
                st.toast("Model metrics and artifacts saved.")
                # Force reload of streamlit assets
                st.rerun()
            except Exception as e:
                st.error(f"Error training models: {e}")
                if 'res' in locals():
                    st.code(res.stderr)
                    
    st.markdown("---")
    
    if comparison_metrics is not None and best_details is not None:
        st.markdown("### Model Comparison Matrix")
        
        # Format the comparison metrics as a DataFrame
        metrics_df = pd.DataFrame.from_dict(comparison_metrics).T
        # Capitalize metric names for table view
        metrics_df.columns = [col.upper() for col in metrics_df.columns]
        st.dataframe(metrics_df.style.highlight_max(axis=0, color='#dbeafe'), use_container_width=True)
        
        # Display Best Model card
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: #10b981;">
            <div class="metric-title">🏆 Chosen Classifier</div>
            <div class="metric-value">{best_details['name']}</div>
            <div class="metric-delta" style="color: #10b981; font-weight: bold;">
                F1-Score: {best_details['metrics']['f1']:.2%} | Accuracy: {best_details['metrics']['accuracy']:.2%} | ROC-AUC: {best_details['metrics']['roc_auc']:.2%}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Plot Model Performance Comparison Chart
        st.markdown("### Visual Performance Metrics Comparison")
        # Prepare data for plotting
        plot_data = []
        for model_name, metrics in comparison_metrics.items():
            for metric_name, score in metrics.items():
                plot_data.append({
                    'Model': model_name,
                    'Metric': metric_name.capitalize(),
                    'Value': score
                })
        plot_df = pd.DataFrame(plot_data)
        
        fig_compare = px.bar(
            plot_df,
            x='Model',
            y='Value',
            color='Metric',
            barmode='group',
            title='Model Performance Metrics Comparison',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_compare.update_layout(yaxis_range=[0.0, 1.0], height=450)
        st.plotly_chart(fig_compare, use_container_width=True)
    else:
        st.info("💡 **Getting Started:** Click the **Train & Optimize Models Now** button above to download the data, run preprocessing, train 5 ML classifiers, and select the best model automatically.")

# ----------------- PAGE 5: CUSTOMER PREDICTION -----------------
elif menu_option == "🔮 Customer Prediction":
    st.markdown("<h1 style='color: #1e3a8a;'>Customer Churn Risk Prediction Form</h1>", unsafe_allow_html=True)
    st.markdown("Input the customer's attributes below to compute real-time churn risk, probability, feature importance, and personalized retention suggestions.")
    
    if best_model is None or pipeline is None:
        st.error("⚠️ **Machine Learning models have not been trained yet!** Please head to the **Model Training** page first to train the classifiers.")
    else:
        st.markdown("### Input Customer Attributes")
        
        # Build form
        with st.form("churn_prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Demographics")
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                
                st.subheader("Billing Configuration")
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check", 
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])
                
            with col2:
                st.subheader("Phone & Internet Services")
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security Addon", ["No", "Yes", "No internet service"])
                online_backup = st.selectbox("Online Backup Addon", ["No", "Yes", "No internet service"])
                
            with col3:
                st.subheader("Premium Features")
                device_protection = st.selectbox("Device Protection Addon", ["No", "Yes", "No internet service"])
                tech_support = st.selectbox("Tech Support Addon", ["No", "Yes", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV Service", ["No", "Yes", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies Service", ["No", "Yes", "No internet service"])
                
                st.subheader("Charges & Tenure")
                tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=12, step=1)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=300.0, value=65.0, step=0.5)
                
                # Auto-calculate TotalCharges but let user edit if they want
                calculated_total = float(tenure * monthly_charges)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=calculated_total, step=5.0)

            submit_prediction = st.form_submit_button("🔮 Predict Customer Churn Risk", type="primary")
            
        if submit_prediction:
            # Map SeniorCitizen selection to numeric string representing 1/0 for raw processing
            sr_val = "1" if senior_citizen == "Yes" else "0"
            
            raw_input = {
                'gender': gender,
                'SeniorCitizen': sr_val,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': int(tenure),
                'PhoneService': phone_service,
                'MultipleLines': multiple_lines,
                'InternetService': internet_service,
                'OnlineSecurity': online_security,
                'OnlineBackup': online_backup,
                'DeviceProtection': device_protection,
                'TechSupport': tech_support,
                'StreamingTV': streaming_tv,
                'StreamingMovies': streaming_movies,
                'Contract': contract,
                'PaperlessBilling': paperless_billing,
                'PaymentMethod': payment_method,
                'MonthlyCharges': float(monthly_charges),
                'TotalCharges': float(total_charges)
            }
            
            with st.spinner("Processing features and calculating churn probability..."):
                # Preprocess the input
                processed_input = preprocess_new_input(raw_input, pipeline)
                
                # Predict probability
                prob = float(best_model.predict_proba(processed_input)[0][1])
                pred = int(best_model.predict(processed_input)[0])
                
                # Set risk variables
                risk_level = "High" if prob >= 0.7 else "Medium" if prob >= 0.3 else "Low"
                risk_class = "risk-high" if risk_level == "High" else "risk-medium" if risk_level == "Medium" else "risk-low"
                
                # Save prediction to history
                log_prediction_history(raw_input, pred, prob)
                
                # Render results in two columns
                st.markdown("## Prediction Results")
                res_col1, res_col2 = st.columns([1, 1])
                
                with res_col1:
                    if pred == 1:
                        st.markdown(f"""
                        <div class="prediction-card-yes">
                            <h2 style='color: #dc2626; margin: 0;'>⚠️ CHURN PREDICTED</h2>
                            <p style='font-size: 16px; margin: 10px 0;'>Probability of leaving: <b style='font-size: 20px;'>{prob:.1%}</b></p>
                            <p style='margin: 0;'>Risk Category: <span class="{risk_class}">{risk_level.upper()} RISK</span></p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="prediction-card-no">
                            <h2 style='color: #16a34a; margin: 0;'>✅ RETAINED PREDICTED</h2>
                            <p style='font-size: 16px; margin: 10px 0;'>Probability of leaving: <b style='font-size: 20px;'>{prob:.1%}</b></p>
                            <p style='margin: 0;'>Risk Category: <span class="{risk_class}">{risk_level.upper()} RISK</span></p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    # Probability Gauge Chart
                    fig_gauge = ob.Figure(ob.Indicator(
                        mode = "gauge+number",
                        value = prob * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Churn Probability (%)", 'font': {'size': 18, 'color': '#1e3a8a'}},
                        gauge = {
                            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#1e3a8a"},
                            'bar': {'color': "#1e3a8a" if pred == 0 else "#dc2626"},
                            'bgcolor': "white",
                            'borderwidth': 2,
                            'bordercolor': "#cbd5e0",
                            'steps': [
                                {'range': [0, 30], 'color': '#dcfce7'},
                                {'range': [30, 70], 'color': '#fef3c7'},
                                {'range': [70, 100], 'color': '#fee2e2'}
                            ]
                        }
                    ))
                    fig_gauge.update_layout(height=260, margin=dict(t=30, b=0, l=30, r=30))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                with res_col2:
                    st.markdown("### Personalized Retention Recommendations")
                    recs = get_retention_recommendations(raw_input, prob)
                    for r in recs:
                        with st.expander(f"💡 **{r['category']}**: {r['action']}", expanded=True):
                            st.write(r['details'])
                            
                st.markdown("---")
                
                # Model Explainability section
                st.markdown("### Model Explainability")
                explain_col1, explain_col2 = st.columns([1, 1])
                
                with explain_col1:
                    # Plot Feature Importances
                    if hasattr(best_model, "feature_importances_") and feature_names is not None:
                        importances = best_model.feature_importances_
                        # Match importances to feature names
                        imp_df = pd.DataFrame({
                            'Feature': feature_names[:len(importances)],
                            'Importance': importances
                        }).sort_values('Importance', ascending=False).head(10)
                        
                        fig_imp = px.bar(
                            imp_df,
                            x='Importance',
                            y='Feature',
                            orientation='h',
                            title='Top 10 Global Features Influencing Churn',
                            color='Importance',
                            color_continuous_scale=px.colors.sequential.Blues
                        )
                        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'}, height=350)
                        st.plotly_chart(fig_imp, use_container_width=True)
                    elif hasattr(best_model, "coef_") and feature_names is not None:
                        # For Logistic Regression
                        coefficients = best_model.coef_[0]
                        imp_df = pd.DataFrame({
                            'Feature': feature_names[:len(coefficients)],
                            'Coefficient': coefficients,
                            'Importance': np.abs(coefficients)
                        }).sort_values('Importance', ascending=False).head(10)
                        
                        fig_imp = px.bar(
                            imp_df,
                            x='Coefficient',
                            y='Feature',
                            orientation='h',
                            title='Top 10 Coefficients Influencing Churn',
                            color='Coefficient',
                            color_continuous_scale=px.colors.diverging.RdBu
                        )
                        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'}, height=350)
                        st.plotly_chart(fig_imp, use_container_width=True)
                    else:
                        st.info("Feature importance values not directly retrievable for this model class. Standard SVC is non-parametric; global explainability fallback: contract and tenure are highly weighted in tree models.")
                        
                with explain_col2:
                    st.markdown("#### Key Customer Risk Drivers")
                    # Local risk driver analysis
                    drivers = []
                    if contract == 'Month-to-month':
                        drivers.append("🔴 **Month-to-month Contract Type:** High churn potential. Month-to-month subscribers leave at 5x the rate of 1/2 year contracts.")
                    if internet_service == 'Fiber optic':
                        drivers.append("🔴 **Fiber Optic Service:** Customers with Fiber Optic report higher prices and technical friction in the dataset, contributing to churn.")
                    if online_security == 'No':
                        drivers.append("🟡 **No Online Security Addon:** Increases likelihood of churn due to lack of device lock-in and protection value.")
                    if tech_support == 'No':
                        drivers.append("🟡 **No Tech Support Addon:** Customer has no technical support lifeline, making them vulnerable to unresolved service issues.")
                    if tenure <= 12:
                        drivers.append("🔴 **Low Tenure (Onboarding Stage):** Customer is in their first year. Initial year subscribers churn at a much higher frequency than mature accounts.")
                    if payment_method == 'Electronic check':
                        drivers.append("🟡 **Manual Payment (Electronic Check):** Electronic check transactions require active monthly customer decisions, increasing churn trigger points compared to auto-pay.")
                        
                    if drivers:
                        for driver in drivers:
                            st.write(driver)
                    else:
                        st.write("🟢 **Stable Indicators:** Customer profile shows no prominent risk features. Low overall churn drivers.")
                        
                # Download Report button
                st.markdown("### Generate Customer Report PDF")
                report_filename = f"reports/churn_report_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf"
                
                # Check / create report dir
                os.makedirs("reports", exist_ok=True)
                
                try:
                    generate_pdf_report(raw_input, pred, prob, report_filename)
                    with open(report_filename, "rb") as f:
                        pdf_bytes = f.read()
                    
                    st.download_button(
                        label="📄 Download PDF Risk Assessment Report",
                        data=pdf_bytes,
                        file_name=os.path.basename(report_filename),
                        mime="application/pdf",
                        type="primary"
                    )
                except Exception as e:
                    st.error(f"Error generating PDF report: {e}")

# ----------------- PAGE 6: REPORTS -----------------
elif menu_option == "📋 Reports":
    st.markdown("<h1 style='color: #1e3a8a;'>Prediction History & Reports</h1>", unsafe_allow_html=True)
    st.markdown("Browse, filter, and export the persistent history of all customer predictions made by the system.")
    
    history_file = "prediction_history.csv"
    if os.path.exists(history_file):
        history_df = pd.read_csv(history_file)
        
        st.markdown(f"### Historical Predictions Audit Log ({len(history_df)} total records)")
        
        # Display DataFrame
        st.dataframe(history_df, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            # Download CSV Button
            with open(history_file, "r") as f:
                csv_data = f.read()
            st.download_button(
                label="📥 Export Prediction History (CSV)",
                data=csv_data,
                file_name=f"churn_prediction_history_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
            
        with col2:
            if st.button("🗑️ Clear History Log"):
                try:
                    os.remove(history_file)
                    st.success("History log successfully deleted!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error deleting history: {e}")
                    
        # Summary analysis of history
        st.markdown("### Quick History Statistics")
        hist_col1, hist_col2, hist_col3 = st.columns(3)
        with hist_col1:
            churn_count_hist = (history_df['Prediction'] == 'Yes').sum()
            st.metric("Total Predicted Churns", f"{churn_count_hist} customers")
        with hist_col2:
            avg_prob_hist = history_df['Probability'].mean()
            st.metric("Average Churn Probability", f"{avg_prob_hist:.1%}")
        with hist_col3:
            high_risk_count = (history_df['RiskLevel'] == 'High').sum()
            st.metric("High Risk Customers Flagged", f"{high_risk_count}")
    else:
        st.info("ℹ️ **No prediction history yet.** Please perform predictions on the **Customer Prediction** page first, and their results will be logged here.")

# ----------------- PAGE 7: ABOUT -----------------
else:
    st.markdown("<h1 style='color: #1e3a8a;'>About the Churn Prediction System</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    ### Project Background
    Customer churn refers to the loss of clients or customers. Predictively identifying subscribers with a high likelihood of canceling services enables telecom providers to execute targeted retention strategies, significantly improving customer lifetime value and operating margins.
    
    This application utilizes the **IBM Telco Customer Churn** dataset (originally hosted on Kaggle) which describes 7,043 customer accounts and whether they departed within the billing cycle.
    
    
    """)
