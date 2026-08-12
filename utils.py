import os
import pandas as pd
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from typing import Dict, Any, List

def get_retention_recommendations(customer_data: Dict[str, Any], churn_prob: float) -> List[Dict[str, str]]:
    """
    Generates personalized recommendations to retain the customer based on their attributes and churn risk.
    """
    recs = []
    risk_level = "High" if churn_prob >= 0.7 else "Medium" if churn_prob >= 0.3 else "Low"
    
    # 1. Contract Recommendations
    if customer_data.get('Contract') == 'Month-to-month':
        recs.append({
            'category': 'Contract Strategy',
            'action': 'Offer 1-Year or 2-Year Contract Migration',
            'details': 'Month-to-month contracts have the highest churn correlation. Offer a 15% discount on monthly charges if migrating to a 1-year contract, or 25% for a 2-year contract.'
        })
        
    # 2. Payment Method Recommendations
    if customer_data.get('PaymentMethod') == 'Electronic check':
        recs.append({
            'category': 'Billing Optimization',
            'action': 'Promote Auto-Pay Options',
            'details': 'Electronic check users have high churn rates. Incentivize conversion to automatic credit card or bank draft with a one-time bill credit of $10.'
        })
        
    # 3. Security/Support Bundling
    if customer_data.get('InternetService') != 'No':
        unsold_services = []
        if customer_data.get('OnlineSecurity') == 'No':
            unsold_services.append('Online Security')
        if customer_data.get('OnlineBackup') == 'No':
            unsold_services.append('Online Backup')
        if customer_data.get('DeviceProtection') == 'No':
            unsold_services.append('Device Protection')
        if customer_data.get('TechSupport') == 'No':
            unsold_services.append('Tech Support')
            
        if unsold_services:
            services_str = ", ".join(unsold_services)
            recs.append({
                'category': 'Value-Added Services',
                'action': f'Bundle Security & Support Services ({services_str})',
                'details': f'Customers with internet but lacking security or support services are vulnerable. Pitch a discounted "Digital Care Bundle" containing: {services_str}.'
            })
            
    # 4. High Monthly Charges & Low Tenure
    tenure = float(customer_data.get('tenure', 0))
    monthly_charges = float(customer_data.get('MonthlyCharges', 0))
    if tenure < 12 and monthly_charges > 70:
        recs.append({
            'category': 'Pricing / Engagement',
            'action': 'Proactive Welcome Loyalty Discount',
            'details': 'New high-value customers with low tenure are at risk. Send a proactive 3-month loyalty check-in call with a 10% monthly discount code applied to their next bill.'
        })
    elif tenure > 36 and monthly_charges > 85:
        recs.append({
            'category': 'Loyalty Reward',
            'action': 'Long-term Loyalty Premium Upgrade',
            'details': 'Valuable long-term customer facing high charges. Offer a free speed upgrade on fiber internet, or a complimentary streaming service subscription for 6 months.'
        })
        
    # 5. Fiber Optic Internet Check
    if customer_data.get('InternetService') == 'Fiber optic' and risk_level in ['High', 'Medium']:
        recs.append({
            'category': 'Service Quality',
            'action': 'Technical Line Health Check & Survey',
            'details': 'Fiber optic lines offer the highest bandwidth but also report technical friction in this dataset. Initiate a remote line diagnostics test and send a feedback survey with direct escalation path.'
        })
        
    # Standard recommendation if list is empty
    if not recs:
        recs.append({
            'category': 'Standard Retention',
            'action': 'Routine Account Health Review',
            'details': 'Conduct standard annual review of customer services and verify contact info is up to date.'
        })
        
    return recs

def log_prediction_history(customer_data: Dict[str, Any], churn_pred: int, churn_prob: float, filepath: str = "prediction_history.csv") -> None:
    """
    Logs prediction input features and output predictions to a persistent CSV history file.
    """
    row_data = customer_data.copy()
    row_data['Prediction'] = 'Yes' if churn_pred == 1 else 'No'
    row_data['Probability'] = float(churn_prob)
    row_data['RiskLevel'] = "High" if churn_prob >= 0.7 else "Medium" if churn_prob >= 0.3 else "Low"
    row_data['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    df_row = pd.DataFrame([row_data])
    
    if not os.path.exists(filepath):
        df_row.to_csv(filepath, index=False)
    else:
        df_row.to_csv(filepath, mode='a', header=False, index=False)

def generate_pdf_report(customer_data: Dict[str, Any], churn_pred: int, churn_prob: float, output_path: str) -> None:
    """
    Generates a professional PDF report containing the customer's churn risk analysis and retention roadmap.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    story = []
    
    # Styles
    styles = getSampleStyleSheet()
    
    # Custom colors
    primary_color = colors.HexColor("#1A365D")   # Deep navy blue
    secondary_color = colors.HexColor("#2B6CB0") # Slate blue
    accent_color = colors.HexColor("#C53030") if churn_pred == 1 else colors.HexColor("#2F855A") # Red or Green
    text_color = colors.HexColor("#2D3748")      # Dark grey
    bg_light = colors.HexColor("#F7FAFC")        # Off-white
    
    # Setup custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        textColor=primary_color,
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        textColor=colors.HexColor("#718096"),
        spaceAfter=20
    )
    
    h2_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=secondary_color,
        spaceBefore=15,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        textColor=text_color,
        leading=14,
        spaceAfter=6
    )
    
    kpi_title_style = ParagraphStyle(
        'KPITitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        textColor=colors.white,
        alignment=1 # Centered
    )
    
    kpi_val_style = ParagraphStyle(
        'KPIValue',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        textColor=colors.white,
        alignment=1 # Centered
    )
    
    # Header Section
    story.append(Paragraph("Telecom Customer Churn Risk Report", title_style))
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Telecom Customer Churn Prediction System", subtitle_style))
    story.append(Spacer(1, 10))
    
    # Predictions Summary Cards Table
    risk_level = "HIGH RISK" if churn_prob >= 0.7 else "MEDIUM RISK" if churn_prob >= 0.3 else "LOW RISK"
    risk_color = colors.HexColor("#E53E3E") if churn_prob >= 0.7 else colors.HexColor("#DD6B20") if churn_prob >= 0.3 else colors.HexColor("#38A169")
    
    kpi_data = [
        [
            Paragraph("CHURN PREDICTION", kpi_title_style),
            Paragraph("CONFIDENCE SCORE", kpi_title_style),
            Paragraph("RISK ASSESSMENT", kpi_title_style)
        ],
        [
            Paragraph("YES" if churn_pred == 1 else "NO", kpi_val_style),
            Paragraph(f"{churn_prob*100:.1f}%", kpi_val_style),
            Paragraph(risk_level, kpi_val_style)
        ]
    ]
    
    kpi_table = Table(kpi_data, colWidths=[175, 175, 175])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), secondary_color),
        ('BACKGROUND', (2,0), (2,-1), risk_color),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,0), 2),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,1), (-1,1), 8),
        ('INNERGRID', (0,0), (-1,-1), 1, colors.white),
        ('BOX', (0,0), (-1,-1), 1.5, primary_color)
    ]))
    
    story.append(kpi_table)
    story.append(Spacer(1, 20))
    
    # Customer Demographics & Services Info
    story.append(Paragraph("Customer Profile Summary", h2_style))
    
    profile_data = [
        [Paragraph("<b>Feature</b>", body_style), Paragraph("<b>Value</b>", body_style), Paragraph("<b>Service details</b>", body_style), Paragraph("<b>Status</b>", body_style)],
        [Paragraph("Gender / Senior", body_style), Paragraph(f"{customer_data.get('gender')} / {'Yes' if customer_data.get('SeniorCitizen') == 'Yes' or customer_data.get('SeniorCitizen') == 1 else 'No'}", body_style), Paragraph("Internet Service", body_style), Paragraph(str(customer_data.get('InternetService')), body_style)],
        [Paragraph("Partner / Dependents", body_style), Paragraph(f"{customer_data.get('Partner')} / {customer_data.get('Dependents')}", body_style), Paragraph("Online Security", body_style), Paragraph(str(customer_data.get('OnlineSecurity')), body_style)],
        [Paragraph("Tenure (Months)", body_style), Paragraph(str(customer_data.get('tenure')), body_style), Paragraph("Online Backup", body_style), Paragraph(str(customer_data.get('OnlineBackup')), body_style)],
        [Paragraph("Phone Service", body_style), Paragraph(str(customer_data.get('PhoneService')), body_style), Paragraph("Device Protection", body_style), Paragraph(str(customer_data.get('DeviceProtection')), body_style)],
        [Paragraph("Multiple Lines", body_style), Paragraph(str(customer_data.get('MultipleLines')), body_style), Paragraph("Tech Support", body_style), Paragraph(str(customer_data.get('TechSupport')), body_style)],
        [Paragraph("Contract Type", body_style), Paragraph(str(customer_data.get('Contract')), body_style), Paragraph("Streaming TV / Movies", body_style), Paragraph(f"{customer_data.get('StreamingTV')} / {customer_data.get('StreamingMovies')}", body_style)],
        [Paragraph("Monthly Charges", body_style), Paragraph(f"${float(customer_data.get('MonthlyCharges', 0)):.2f}", body_style), Paragraph("Paperless Billing", body_style), Paragraph(str(customer_data.get('PaperlessBilling')), body_style)],
        [Paragraph("Total Charges", body_style), Paragraph(f"${float(customer_data.get('TotalCharges', 0)):.2f}", body_style), Paragraph("Payment Method", body_style), Paragraph(str(customer_data.get('PaymentMethod')), body_style)]
    ]
    
    profile_table = Table(profile_data, colWidths=[125, 125, 150, 125])
    profile_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), bg_light),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('INNERGRID', (0,0), (-1,-1), 0.25, colors.HexColor("#E2E8F0")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E0"))
    ]))
    
    story.append(profile_table)
    story.append(Spacer(1, 20))
    
    # Retention Recommendations
    story.append(Paragraph("Personalized Customer Retention Roadmap", h2_style))
    story.append(Paragraph("The system has generated the following tactical customer retention recommendations to decrease churn risk:", body_style))
    story.append(Spacer(1, 5))
    
    recs = get_retention_recommendations(customer_data, churn_prob)
    
    rec_table_data = [
        [Paragraph("<b>Category</b>", body_style), Paragraph("<b>Action Item</b>", body_style), Paragraph("<b>Implementation Details</b>", body_style)]
    ]
    
    for r in recs:
        rec_table_data.append([
            Paragraph(f"<b>{r['category']}</b>", body_style),
            Paragraph(r['action'], body_style),
            Paragraph(r['details'], body_style)
        ])
        
    rec_table = Table(rec_table_data, colWidths=[110, 160, 255])
    rec_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), bg_light),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#CBD5E0"))
    ]))
    
    story.append(rec_table)
    story.append(Spacer(1, 30))
    
    # Disclaimer and Footer
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        textColor=colors.HexColor("#A0AEC0"),
        alignment=1 # Centered
    )
    story.append(Paragraph("Disclaimer: This report is generated by a Machine Learning model using statistical correlations. Decisions should be audited by business professionals.", disclaimer_style))
    
    # Build Document
    doc.build(story)
