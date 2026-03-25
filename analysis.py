#!/usr/bin/env python3
"""
Shark Tank India Investment Analysis
=====================================
A comprehensive data analysis project analyzing investment trends,
deal patterns, and shark behavior from Shark Tank India Season 1.

Author: Data Analyst Intern
Date: March 2026
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def load_data(filepath):
    """Load and preprocess the Shark Tank data."""
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()
    return df

def analyze_investments(df):
    """Perform investment analysis."""
    total_investment = df['Investment Amount (In Lakhs INR)'].sum()
    avg_investment = df[df['Investment Amount (In Lakhs INR)'] > 0]['Investment Amount (In Lakhs INR)'].mean()

    print(f"Total Investment: ₹{total_investment:.0f} Lakhs")
    print(f"Average Investment: ₹{avg_investment:.0f} Lakhs")

    return total_investment, avg_investment

def main():
    # Load data
    df = load_data('data/shark_tank_data.csv')

    # Display basic info
    print(f"Dataset Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")

    # Analyze investments
    analyze_investments(df)

    # Generate visualizations
    print("\nGenerating visualizations...")
    # Add your visualization code here

    print("\nAnalysis completed!")

if __name__ == "__main__":
    main()
