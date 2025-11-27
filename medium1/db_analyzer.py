#!/usr/bin/env python3
"""db_analyzer.py
Automatic SQLite database inspector, visualization generator, report builder and email sender.

Usage:
    python db_analyzer.py --db data.db --email recipient@example.com

If SMTP settings are provided via environment (see .env.example) the script can send the report by email.
"""
import os
import sys
import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from jinja2 import Template
from fpdf import FPDF

from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
import smtplib

try:
    from config import smtp_config, DEFAULT_RECIPIENT
except Exception:
    smtp_config = None
    DEFAULT_RECIPIENT = None

OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


def discover_tables(conn):
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    rows = cur.fetchall()
    return [r[0] for r in rows]


def analyze_table(conn, table_name):
    df = pd.read_sql_query(f"SELECT * FROM '{table_name}'", conn)
    info = {
        "table": table_name,
        "rows": len(df),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "nulls": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(include='all').to_dict(),
    }
    return df, info


def save_chart_sales_by_category(conn, out_path):
    """Chart 1: Sales Amount by Customer Category (Bar Chart)"""
    try:
        query = """
        SELECT 
            COALESCE(cch.[Customer Category Hrchy L1 Name], 'Unknown') as Category,
            SUM(COALESCE(st.[Sales Amount], 0)) as Total_Sales
        FROM dbo_F_Sales_Transaction st
        LEFT JOIN dbo_D_Customer c ON st.[Customer Key] = c.[Customer Key]
        LEFT JOIN dbo_D_Customer_Category_Hierarchy cch ON c.[Customer Category Hrchy Key] = cch.[Customer Category Hrchy Key]
        WHERE st.[Deleted Flag] = 0 AND c.[Deleted Flag] = 0
        GROUP BY cch.[Customer Category Hrchy L1 Name]
        ORDER BY Total_Sales DESC
        LIMIT 10
        """
        df = pd.read_sql_query(query, conn)
        
        if len(df) == 0:
            plt.figure(figsize=(8, 5))
            plt.text(0.5, 0.5, 'No sales data available', ha='center', va='center')
            plt.axis('off')
            plt.title('Sales Amount by Customer Category')
            plt.savefig(out_path, dpi=200)
            plt.close()
            return
        
        plt.figure(figsize=(10, 6))
        colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(df)))
        bars = plt.bar(df['Category'], df['Total_Sales'], color=colors, edgecolor='navy', linewidth=1.5)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'${height:,.0f}',
                    ha='center', va='bottom', fontsize=9)
        
        plt.title('Sales Amount by Customer Category', fontsize=14, fontweight='bold')
        plt.ylabel('Total Sales Amount ($)', fontsize=11)
        plt.xlabel('Customer Category', fontsize=11)
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error creating chart 1: {e}")
        plt.figure(figsize=(8, 5))
        plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center', fontsize=10)
        plt.axis('off')
        plt.savefig(out_path, dpi=200)
        plt.close()


def save_chart_monthly_trend(conn, out_path):
    """Chart 2: Monthly Net Sales Amount Trend (Line Chart)"""
    try:
        query = """
        SELECT 
            SUBSTR([Posting Date], 1, 7) as Month,
            SUM(COALESCE([Net Sales Amount], 0)) as Total_Net_Sales
        FROM dbo_F_Sales_Transaction
        WHERE [Deleted Flag] = 0 AND [Posting Date] IS NOT NULL
        GROUP BY SUBSTR([Posting Date], 1, 7)
        ORDER BY Month
        """
        df = pd.read_sql_query(query, conn)
        
        if len(df) == 0:
            plt.figure(figsize=(10, 5))
            plt.text(0.5, 0.5, 'No date data available', ha='center', va='center')
            plt.axis('off')
            plt.title('Monthly Net Sales Trend')
            plt.savefig(out_path, dpi=200)
            plt.close()
            return
        
        # Convert Month string to datetime for proper x-axis
        df['Month'] = pd.to_datetime(df['Month'])
        df = df.sort_values('Month')
        
        plt.figure(figsize=(12, 6))
        plt.plot(df['Month'], df['Total_Net_Sales'], marker='o', linewidth=2.5, markersize=8, color='#2E86AB', label='Net Sales')
        
        # Fill area under curve
        plt.fill_between(df['Month'], df['Total_Net_Sales'], alpha=0.2, color='#2E86AB')
        
        # Add value labels on points
        for i, (month, sales) in enumerate(zip(df['Month'], df['Total_Net_Sales'])):
            plt.text(month, sales, f'${sales:,.0f}', ha='center', va='bottom', fontsize=8)
        
        plt.title('Monthly Net Sales Amount Trend', fontsize=14, fontweight='bold')
        plt.ylabel('Net Sales Amount ($)', fontsize=11)
        plt.xlabel('Month', fontsize=11)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error creating chart 2: {e}")
        plt.figure(figsize=(10, 5))
        plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center', fontsize=10)
        plt.axis('off')
        plt.savefig(out_path, dpi=200)
        plt.close()


def save_chart_profit_vs_discount(conn, out_path):
    """Chart 3: Gross Profit Amount vs. Discount Amount (Scatter Plot)"""
    try:
        query = """
        SELECT 
            COALESCE([Discount Amount], 0) as Discount,
            COALESCE([Gross Profit Amount], 0) as Gross_Profit
        FROM dbo_F_Sales_Transaction
        WHERE [Deleted Flag] = 0 AND [Gross Profit Amount] IS NOT NULL
        LIMIT 5000
        """
        df = pd.read_sql_query(query, conn)
        
        if len(df) == 0:
            plt.figure(figsize=(8, 6))
            plt.text(0.5, 0.5, 'No sales data available', ha='center', va='center')
            plt.axis('off')
            plt.title('Gross Profit vs. Discount Relationship')
            plt.savefig(out_path, dpi=200)
            plt.close()
            return
        
        plt.figure(figsize=(10, 7))
        
        # Create scatter plot with color gradient based on frequency
        scatter = plt.scatter(df['Discount'], df['Gross_Profit'], 
                            alpha=0.5, s=50, c=df['Gross_Profit'], 
                            cmap='RdYlGn', edgecolors='black', linewidth=0.5)
        
        # Add colorbar
        cbar = plt.colorbar(scatter)
        cbar.set_label('Gross Profit Amount ($)', fontsize=10)
        
        # Add trend line
        z = np.polyfit(df['Discount'].dropna(), df['Gross_Profit'].dropna(), 1)
        p = np.poly1d(z)
        x_line = np.linspace(df['Discount'].min(), df['Discount'].max(), 100)
        plt.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, label='Trend Line')
        
        plt.title('Gross Profit Amount vs. Discount Amount', fontsize=14, fontweight='bold')
        plt.xlabel('Discount Amount ($)', fontsize=11)
        plt.ylabel('Gross Profit Amount ($)', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error creating chart 3: {e}")
        plt.figure(figsize=(8, 6))
        plt.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center', fontsize=10)
        plt.axis('off')
        plt.savefig(out_path, dpi=200)
        plt.close()


def build_html_report(summary, per_table_info, image_paths, out_path):
    import base64
    
    # Convert image files to base64
    image_data = []
    for img_path in image_paths:
        try:
            with open(img_path, 'rb') as f:
                img_base64 = base64.b64encode(f.read()).decode('utf-8')
                image_data.append(img_base64)
        except Exception as e:
            print(f"Warning: Could not read image {img_path}: {e}")
            image_data.append("")
    
    tpl = Template("""
    <html>
      <head>
        <meta charset="utf-8">
        <title>Database Analysis Report - SegFault</title>
        <style>
          * { margin: 0; padding: 0; box-sizing: border-box; }
          body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
          }
          .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow: hidden;
          }
          .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
          }
          .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
          }
          .header .team-name {
            font-size: 1.2em;
            opacity: 0.9;
          }
          .content {
            padding: 40px;
          }
          .email-section {
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            padding: 20px;
            margin-bottom: 30px;
            border-radius: 5px;
            font-family: 'Courier New', monospace;
            white-space: pre-wrap;
            word-wrap: break-word;
            font-size: 0.9em;
            line-height: 1.5;
          }
          .summary-box {
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
            border-radius: 8px;
            padding: 25px;
            margin-bottom: 30px;
            border: 1px solid #667eea;
          }
          .summary-box h2 {
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.5em;
          }
          .summary-stats {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
          }
          .stat-item {
            background: white;
            padding: 15px;
            border-radius: 5px;
            border-left: 4px solid #764ba2;
          }
          .stat-label {
            font-size: 0.9em;
            color: #666;
            text-transform: uppercase;
            letter-spacing: 1px;
          }
          .stat-value {
            font-size: 1.8em;
            font-weight: bold;
            color: #667eea;
            margin-top: 5px;
          }
          .timestamp {
            color: #888;
            font-size: 0.9em;
            margin-top: 10px;
          }
          .insights-section h2 {
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.5em;
          }
          .insights-list {
            list-style: none;
            counter-reset: insights;
          }
          .insights-list li {
            background: white;
            padding: 15px;
            margin-bottom: 15px;
            border-radius: 5px;
            border-left: 4px solid #764ba2;
            counter-increment: insights;
          }
          .insights-list li:before {
            content: counter(insights);
            display: inline-block;
            background: #667eea;
            color: white;
            width: 25px;
            height: 25px;
            border-radius: 50%;
            text-align: center;
            line-height: 25px;
            margin-right: 10px;
            font-weight: bold;
            font-size: 0.9em;
          }
          .visualizations-section h2 {
            color: #667eea;
            margin-bottom: 30px;
            font-size: 1.5em;
            margin-top: 40px;
          }
          .chart-container {
            margin-bottom: 40px;
            text-align: center;
          }
          .chart-container img {
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
          }
          .footer {
            background: #f8f9fa;
            padding: 30px;
            text-align: center;
            border-top: 1px solid #ddd;
            font-size: 0.9em;
            color: #666;
          }
          .footer .signature {
            margin-top: 10px;
            font-weight: bold;
            color: #667eea;
          }
        </style>
      </head>
      <body>
        <div class="container">
          <div class="header">
            <h1>📊 Database Analysis Report</h1>
            <p class="team-name">Team: SegFault</p>
            <p class="team-name">AI CODEFIX 2025</p>
          </div>

          <div class="content">
            <!-- Email Template Section -->
            <div class="email-section">{{ email_format }}</div>

            <!-- Summary Section -->
            <div class="summary-box">
              <h2>Database Summary</h2>
              <div class="summary-stats">
                <div class="stat-item">
                  <div class="stat-label">Total Tables</div>
                  <div class="stat-value">{{ summary.total_tables }}</div>
                </div>
                <div class="stat-item">
                  <div class="stat-label">Total Records</div>
                  <div class="stat-value">{{ summary.total_records }}</div>
                </div>
              </div>
              <div class="timestamp">Analysis Date: {{ ts }}</div>
            </div>

            <!-- Key Insights Section -->
            <div class="insights-section">
              <h2>🔍 Key Insights</h2>
              <ul class="insights-list">
              {% for insight in summary.insights %}
                <li>{{ insight }}</li>
              {% endfor %}
              </ul>
            </div>

            <!-- Visualizations Section -->
            <div class="visualizations-section">
              <h2>📈 Visualizations</h2>
              {% for p in image_data %}
                <div class="chart-container">
                  <img src="data:image/png;base64,{{ p }}" alt="Chart" style="max-width: 900px; width: 100%;">
                </div>
              {% endfor %}
            </div>
          </div>

          <div class="footer">
            <p>This report was automatically generated using AI-powered database analysis.</p>
            <div class="signature">
              SegFault<br/>
              AI CODEFIX 2025
            </div>
          </div>
        </div>
      </body>
    </html>
    """)
    
    timestamp = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')
    
    # Format the email template text
    email_format = """Dear Recipient,

Please find the automated database analysis report below.

=== DATABASE SUMMARY ===
- Total Tables: {}
- Total Records: {}
- Analysis Date: {}

=== KEY INSIGHTS ===
1. {}
2. {}
3. {}

PDF( report with charts  Professional  business report with visualization and chart ) 
[Attached: chart1.png, chart2.png, chart3.png]

Best regards,
SegFault
AI CODEFIX 2025""".format(
        summary['total_tables'],
        summary['total_records'],
        timestamp,
        summary['insights'][0] if len(summary['insights']) > 0 else 'Database analysis complete',
        summary['insights'][1] if len(summary['insights']) > 1 else 'Multiple tables analyzed',
        summary['insights'][2] if len(summary['insights']) > 2 else 'Visualizations generated'
    )
    
    html = tpl.render(
        ts=timestamp, 
        summary=summary, 
        per_table_info=per_table_info, 
        image_data=image_data,
        email_format=email_format
    )
    out_path.write_text(html, encoding='utf-8')


def build_pdf_from_html_and_images(title, html_path, image_paths, out_pdf_path, summary=None):
    """Create a professional PDF report with title, content, and embedded charts"""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib import colors
    from datetime import datetime
    
    doc = SimpleDocTemplate(str(out_pdf_path), pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=28,
        textColor='#667eea',
        spaceAfter=12,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    subtitle_style = ParagraphStyle(
        'SubTitle',
        parent=styles['Normal'],
        fontSize=12,
        textColor='#764ba2',
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Oblique'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor='#667eea',
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    # Add title page
    story.append(Paragraph(title, title_style))
    story.append(Paragraph("Automated Database Analysis & Insights", subtitle_style))
    story.append(Spacer(1, 0.3*inch))
    
    # Add summary info
    story.append(Paragraph("<b>Team:</b> SegFault", styles['Normal']))
    story.append(Paragraph("<b>Event:</b> AI CODEFIX 2025", styles['Normal']))
    story.append(Paragraph(f"<b>Generated:</b> {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Add executive summary if available
    if summary:
        story.append(Paragraph("Executive Summary", heading_style))
        story.append(Spacer(1, 0.1*inch))
        
        # Summary table
        summary_data = [
            ['Metric', 'Value'],
            ['Total Tables', str(summary.get('total_tables', 'N/A'))],
            ['Total Records', f"{summary.get('total_records', 'N/A'):,}"],
        ]
        
        summary_table = Table(summary_data, colWidths=[3*inch, 3*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#667eea')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 11),
        ]))
        
        story.append(summary_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Key insights
        if summary.get('insights'):
            story.append(Paragraph("Key Insights", heading_style))
            story.append(Spacer(1, 0.1*inch))
            for i, insight in enumerate(summary['insights'][:5], 1):
                story.append(Paragraph(f"<b>{i}.</b> {insight}", styles['Normal']))
                story.append(Spacer(1, 0.1*inch))
        
        story.append(Spacer(1, 0.2*inch))
    
    # Add charts
    for i, img_path in enumerate(image_paths, 1):
        try:
            story.append(PageBreak())
            
            if i == 1:
                title_text = "Chart 1: Sales Amount by Customer Category"
                description = "This bar chart displays the total sales amount segmented by customer category hierarchy level 1. It helps identify which customer categories contribute most to overall sales revenue."
            elif i == 2:
                title_text = "Chart 2: Monthly Net Sales Amount Trend"
                description = "This line chart shows the monthly trend of net sales amounts over time. It reveals sales patterns, seasonal variations, and helps identify growth or decline periods."
            else:
                title_text = "Chart 3: Gross Profit vs. Discount Relationship"
                description = "This scatter plot analyzes the relationship between discount amounts and gross profit. The trend line helps identify the impact of discounts on profitability."
            
            story.append(Paragraph(title_text, heading_style))
            story.append(Spacer(1, 0.1*inch))
            story.append(Paragraph(description, styles['Normal']))
            story.append(Spacer(1, 0.2*inch))
            
            img = Image(str(img_path), width=7*inch, height=4.5*inch)
            story.append(img)
            story.append(Spacer(1, 0.2*inch))
        except Exception as e:
            story.append(Paragraph(f"<i>Chart {i} could not be embedded: {str(e)}</i>", styles['Normal']))
    
    # Add footer/conclusion page
    story.append(PageBreak())
    story.append(Paragraph("Report Conclusion", heading_style))
    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph(
        "This automated database analysis report provides comprehensive insights into your business data. "
        "The visualizations highlight key metrics and trends that can inform strategic business decisions. "
        "For detailed information and further analysis, please review the accompanying HTML report and attached data files.",
        styles['Normal']
    ))
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph("<b>Recommendations:</b>", heading_style))
    story.append(Paragraph("1. Review sales trends and adjust strategies based on identified patterns", styles['Normal']))
    story.append(Paragraph("2. Analyze discount effectiveness and its impact on profitability", styles['Normal']))
    story.append(Paragraph("3. Focus on top-performing customer categories for growth opportunities", styles['Normal']))
    story.append(Paragraph("4. Monitor monthly trends for seasonal planning and forecasting", styles['Normal']))
    
    # Build PDF
    doc.build(story)


def send_email(smtp_cfg, sender, recipient, subject, body_text, attachments=None, images=None, html_body=None):
    msg = MIMEMultipart()
    msg['From'] = sender
    msg['To'] = recipient
    msg['Subject'] = subject

    # prefer HTML body if provided
    if html_body:
        part = MIMEText(html_body, 'html')
        msg.attach(part)
    else:
        msg.attach(MIMEText(body_text, 'plain'))

    # attach attachments
    attachments = attachments or []
    for p in attachments:
        with open(p, 'rb') as f:
            part = MIMEApplication(f.read(), Name=Path(p).name)
            part['Content-Disposition'] = f'attachment; filename="{Path(p).name}"'
            msg.attach(part)

    # inline images
    images = images or []
    for img_path in images:
        with open(img_path, 'rb') as f:
            img = MIMEImage(f.read())
            img.add_header('Content-ID', f'<{Path(img_path).name}>')
            img.add_header('Content-Disposition', 'inline', filename=Path(img_path).name)
            msg.attach(img)

    # send
    server = smtplib.SMTP(smtp_cfg['server'], smtp_cfg['port'], timeout=30)
    try:
        if smtp_cfg.get('use_tls'):
            server.starttls()
        if smtp_cfg.get('password'):
            server.login(smtp_cfg['sender'], smtp_cfg['password'])
        server.send_message(msg)
    finally:
        server.quit()


def main():
    parser = argparse.ArgumentParser(description='Analyze SQLite DB and send automated report')
    parser.add_argument('--db', required=False, default='data.db', help='Path to SQLite database')
    parser.add_argument('--email', required=False, help='Recipient email address')
    parser.add_argument('--no-email', action='store_true', help='Generate report but do not send email')
    parser.add_argument('--outdir', default='output', help='Output directory')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Database {db_path} not found. You can create a sample with create_sample_db.py")
        sys.exit(1)

    conn = sqlite3.connect(str(db_path))
    tables = discover_tables(conn)
    per_table_info = []
    total_records = 0
    dfs = {}

    for t in tables:
        df, info = analyze_table(conn, t)
        per_table_info.append(info)
        dfs[t] = df
        total_records += info['rows']

    # summary
    summary = {
        'total_tables': len(tables),
        'total_records': total_records,
        'insights': []
    }

    # Chart 1: Sales Amount by Customer Category
    chart1 = outdir / 'chart1_sales_by_category.png'
    save_chart_sales_by_category(conn, chart1)

    # Chart 2: Monthly Net Sales Amount Trend
    chart2 = outdir / 'chart2_monthly_trend.png'
    save_chart_monthly_trend(conn, chart2)

    # Chart 3: Gross Profit vs. Discount Amount
    chart3 = outdir / 'chart3_profit_vs_discount.png'
    save_chart_profit_vs_discount(conn, chart3)

    # Build insights (domain-specific for sales analysis)
    try:
        # Insight 1: Sales Performance vs Goal
        goal_query = "SELECT SUM([Sales Goal Amount]) as total_goal FROM dbo_F_Sales_Goal WHERE [Deleted Flag] = 0"
        goal_result = pd.read_sql_query(goal_query, conn)
        total_goal = goal_result['total_goal'].values[0] or 0
        
        sales_query = "SELECT SUM([Net Sales Amount]) as total_sales FROM dbo_F_Sales_Transaction WHERE [Deleted Flag] = 0"
        sales_result = pd.read_sql_query(sales_query, conn)
        total_sales = sales_result['total_sales'].values[0] or 0
        
        if total_goal > 0:
            goal_achievement = (total_sales / total_goal) * 100
            summary['insights'].append(f"Sales Performance: Achieved ${total_sales:,.0f} against goal of ${total_goal:,.0f} ({goal_achievement:.1f}% achievement)")
        else:
            summary['insights'].append(f"Total Net Sales Amount: ${total_sales:,.0f}")
    except Exception as e:
        summary['insights'].append(f"Sales Analysis: Data available for review")
    
    try:
        # Insight 2: Top Customers
        top_customers_query = """
        SELECT TOP 5 c.[Customer Name], SUM(st.[Gross Profit Amount]) as total_profit
        FROM dbo_F_Sales_Transaction st
        LEFT JOIN dbo_D_Customer c ON st.[Customer Key] = c.[Customer Key]
        WHERE st.[Deleted Flag] = 0 AND c.[Deleted Flag] = 0
        GROUP BY c.[Customer Name]
        ORDER BY total_profit DESC
        """
        top_customers = pd.read_sql_query(top_customers_query, conn)
        if len(top_customers) > 0:
            top_cust = top_customers.iloc[0]
            summary['insights'].append(f"Top Customer by Profit: {top_cust['Customer Name']} with ${top_cust['total_profit']:,.0f} gross profit")
    except Exception as e:
        pass
    
    try:
        # Insight 3: Discount Impact
        discount_query = """
        SELECT 
            AVG([Gross Profit Amount]) as avg_profit_with_discount,
            SUM([Discount Amount]) as total_discounts
        FROM dbo_F_Sales_Transaction
        WHERE [Deleted Flag] = 0 AND [Discount Amount] > 0
        """
        discount_result = pd.read_sql_query(discount_query, conn)
        total_discount = discount_result['total_discounts'].values[0] or 0
        summary['insights'].append(f"Total Discounts Applied: ${total_discount:,.0f}")
    except Exception as e:
        pass
    
    if len(summary['insights']) < 3:
        summary['insights'].append('Database analysis complete with multiple tables and transactions')

    # build HTML report
    image_paths = [str(chart1), str(chart2), str(chart3)]
    html_out = outdir / 'report.html'
    build_html_report(summary, per_table_info, image_paths, html_out)

    # build PDF
    pdf_out = outdir / 'report.pdf'
    build_pdf_from_html_and_images('Database Analysis Report', html_out, image_paths, pdf_out, summary=summary)

    print('Report generated:')
    print(' -', html_out)
    print(' -', pdf_out)
    print(' - charts:', chart1, chart2, chart3)

    # send email if requested
    if not args.no_email:
        recipient = args.email or DEFAULT_RECIPIENT
        if not recipient:
            print('No recipient configured. Use --email or set DEFAULT_RECIPIENT in config/.env. Skipping email.')
            return
        if smtp_config is None:
            print('SMTP configuration not found (config.py). Skipping email send.')
            return
        smtp_cfg = smtp_config()
        subject = 'Database Analysis Report - SegFault'
        
        # Format email body with the specified template
        timestamp = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')
        body_text = f"""Dear Recipient,

Please find the automated database analysis report below.

=== DATABASE SUMMARY ===
- Total Tables: {summary['total_tables']}
- Total Records: {summary['total_records']}
- Analysis Date: {timestamp}

=== KEY INSIGHTS ===
1. {summary['insights'][0] if len(summary['insights']) > 0 else 'Database analysis complete'}
2. {summary['insights'][1] if len(summary['insights']) > 1 else 'Multiple tables analyzed'}
3. {summary['insights'][2] if len(summary['insights']) > 2 else 'Visualizations generated'}

PDF( report with charts  Professional  business report with visualization and chart ) 
[Attached: chart1.png, chart2.png, chart3.png]

Best regards,
SegFault
AI CODEFIX 2025"""
        
        attachments = [pdf_out]
        images = [chart1, chart2, chart3]
        try:
            send_email(smtp_cfg, smtp_cfg['sender'], recipient, subject, body_text, attachments=attachments, images=images, html_body=None)
            print(f'Report emailed to {recipient}')
        except Exception as e:
            print('Failed to send email:', e)


if __name__ == '__main__':
    main()
