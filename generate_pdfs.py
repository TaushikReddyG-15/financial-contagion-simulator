import pandas as pd
from fpdf import FPDF
import os

print("Scanning for low capital...")
df = pd.read_csv('data/raw/banks_daily_data.csv', usecols=['date', 'institution_id', 'tier1_capital_ratio', 'total_capital_ratio', 'capital_buffer'])

# Find abnormally low capital
# Basel III tier 1 min is ~0.06 or 0.08 depending on buffer. Let's find anything < 0.04
low_tier1 = df[df['tier1_capital_ratio'] < 0.06]
low_total = df[df['total_capital_ratio'] < 0.08]
low_buffer = df[df['capital_buffer'] < 0.0]

print("Low tier 1 shape:", low_tier1.shape)
print("Low total shape:", low_total.shape)
print("Low buffer shape:", low_buffer.shape)

if len(low_tier1) > 0:
    print("Low Tier 1 dates:", list(low_tier1['date'].unique()))
if len(low_total) > 0:
    print("Low Total dates:", list(low_total['date'].unique()))
if len(low_buffer) > 0:
    print("Low Buffer dates:", list(low_buffer['date'].unique()))

print("Generating PDFs...")
# 1. Crises PDF
pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=15, style='B')
pdf.cell(200, 10, txt="Financial Crises Start and End Dates", ln=1, align='C')
pdf.set_font("Arial", size=12)

crises = [
    ("China Yuan Devaluation", "2015-08-11", "2015-09-15"),
    ("Demonetization", "2016-11-08", "2016-12-31"),
    ("IL&FS Crisis", "2018-09-21", "2018-11-30"),
    ("Yes Bank Stress", "2019-03-05", "2020-03-04"),
    ("Yes Bank Moratorium", "2020-03-05", "2020-03-13"),
    ("COVID-19 PANDEMIC", "2020-03-15", "2020-06-30"),
    ("Second COVID Wave", "2021-04-01", "2021-05-31"),
    ("RBI Rate Hike Stress", "2022-05-04", "2022-09-30"),
    ("SVB Global Contagion", "2023-03-10", "2023-04-15"),
]

pdf.cell(200, 10, txt="", ln=1, align='L')
for name, start, end in crises:
    pdf.set_font("Arial", size=12, style='B')
    pdf.cell(50, 10, txt=f"{name}:", ln=0)
    pdf.set_font("Arial", size=12)
    pdf.cell(100, 10, txt=f"Start: {start}  |  End: {end}", ln=1)

pdf.output("crisis_dates.pdf")

# 2. Usernames & Passwords PDF
from src.security.auth import USERS_CONFIG

pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=15, style='B')
pdf.cell(200, 10, txt="Usernames and Passwords", ln=1, align='C')
pdf.set_font("Arial", size=10)

pdf.cell(200, 10, txt="", ln=1, align='L')

pdf.set_font("Arial", size=10, style='B')
pdf.cell(40, 10, txt="Username", border=1)
pdf.cell(60, 10, txt="Password", border=1)
pdf.cell(60, 10, txt="Bank Name", border=1)
pdf.cell(30, 10, txt="Role", border=1, ln=1)

pdf.set_font("Arial", size=9)
for username, password, bank_name, bank_short, role, accent_color in USERS_CONFIG:
    pdf.cell(40, 10, txt=str(username), border=1)
    pdf.cell(60, 10, txt=str(password), border=1)
    pdf.cell(60, 10, txt=str(bank_name[:30]), border=1)
    pdf.cell(30, 10, txt=str(role), border=1, ln=1)

pdf.output("usernames_passwords.pdf")

print("Done generating PDFs.")
