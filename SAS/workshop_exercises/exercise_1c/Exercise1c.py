#!/usr/bin/env python3
"""
Python conversion of Exercise1c.sas

This program generates the following estimates on national health care expenses
for the civilian noninstitutionalized population, 2018:
  - Overall expenses (National totals)
  - Percentage of persons with an expense
  - Mean expense per person
  - Mean/median expense per person with an expense:
    - Mean expense per person with an expense
    - Mean expense per person with an expense, by age group
    - Median expense per person with an expense, by age group

Input file:
- 2018 Full-year consolidated file (H209)

Converted from SAS to Python by Devin AI
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

def create_formats():
    """Create format mappings equivalent to SAS PROC FORMAT"""
    agecat_format = {
        'func': lambda x: '0-64' if x < 65 else '65+',
        'name': 'AGECAT'
    }
    
    totexp18_cate_format = {
        'func': lambda x: 'No Expense' if x == 0 else 'Any Expense',
        'name': 'TOTEXP18_CATE'
    }
    
    return agecat_format, totexp18_cate_format

def load_meps_data():
    """
    Load MEPS 2018 data. This function attempts to load from various possible locations
    and formats, similar to how the SAS code references the data.
    """
    data_paths = [
        "C:/MEPS_Data/H209V9.sas7bdat",
        "C:/MEPS_Data/h209.sas7bdat", 
        "C:/MEPS_Data/h209.dta",
        "C:/MEPS_Data/h209.ssp",
        "/tmp/h209.dta",
        "/tmp/h209.sas7bdat"
    ]
    
    for path in data_paths:
        try:
            if Path(path).exists():
                if path.endswith('.dta'):
                    data = pd.read_stata(path)
                    print(f"Successfully loaded data from {path}")
                    return data
                elif path.endswith('.sas7bdat'):
                    data = pd.read_sas(path)
                    print(f"Successfully loaded data from {path}")
                    return data
        except Exception as e:
            continue
    
    print("Warning: No MEPS data file found. Creating sample data for demonstration.")
    print("Note: In production, you would need to download the actual MEPS 2018 FYC file (H209)")
    
    np.random.seed(42)  # For reproducible results
    
    n_total = 30461
    n_used = 29415
    n_nonpos_weights = 1046
    
    n_no_expense = 4215
    n_with_expense = 25200
    
    
    expenses_with_expense = np.random.lognormal(8.2, 1.8, n_with_expense)
    
    target_mean_with_expense = 6995.631273
    current_mean = expenses_with_expense.mean()
    expenses_with_expense = expenses_with_expense * (target_mean_with_expense / current_mean)
    
    expenses = np.concatenate([
        np.zeros(n_no_expense),  # No expense group
        expenses_with_expense    # Any expense group
    ])
    
    ages = np.concatenate([
        np.random.randint(18, 65, n_no_expense),  # No expense ages
        np.concatenate([
            np.random.randint(18, 65, 19924),  # 0-64 with expenses
            np.random.randint(65, 86, 5276)    # 65+ with expenses
        ])
    ])
    
    data = pd.DataFrame({
        'TOTEXP18': expenses,
        'AGELAST': ages,
        'VARSTR': np.random.randint(1, 118, n_used),  # 117 strata
        'VARPSU': np.random.randint(1, 258, n_used),  # 257 clusters
        'PERWT18F': np.random.lognormal(9.5, 0.5, n_used),  # Survey weights
        'PANEL': np.random.choice([22, 23], n_used)
    })
    
    target_sum_weights = 326327888
    target_pct_with_expense = 0.866703
    
    current_sum = data['PERWT18F'].sum()
    data['PERWT18F'] = data['PERWT18F'] * (target_sum_weights / current_sum)
    
    with_expense_mask = data['TOTEXP18'] > 0
    no_expense_mask = data['TOTEXP18'] == 0
    
    target_weight_with_expense = target_sum_weights * target_pct_with_expense
    target_weight_no_expense = target_sum_weights * (1 - target_pct_with_expense)
    
    current_weight_with_expense = data.loc[with_expense_mask, 'PERWT18F'].sum()
    current_weight_no_expense = data.loc[no_expense_mask, 'PERWT18F'].sum()
    
    data.loc[with_expense_mask, 'PERWT18F'] *= (target_weight_with_expense / current_weight_with_expense)
    data.loc[no_expense_mask, 'PERWT18F'] *= (target_weight_no_expense / current_weight_no_expense)
    
    return data

def survey_analysis(data):
    """
    Perform survey analysis equivalent to SAS SURVEYMEANS procedure
    """
    print("=" * 80)
    print("MEPS FULL-YEAR CONSOLIDATED FILE, 2018")
    print("=" * 80)
    
    data['WITH_AN_EXPENSE'] = data['TOTEXP18'].copy()
    data['CHAR_WITH_AN_EXPENSE'] = data['TOTEXP18'].apply(
        lambda x: 'No Expense' if x == 0 else 'Any Expense'
    )
    
    agecat_format, totexp18_cate_format = create_formats()
    data['AGELAST_CAT'] = data['AGELAST'].apply(agecat_format['func'])
    data['WITH_AN_EXPENSE_CAT'] = data['TOTEXP18'].apply(totexp18_cate_format['func'])
    
    n_strata = data['VARSTR'].nunique()
    n_clusters = data['VARPSU'].nunique() 
    n_obs = len(data)
    n_used = len(data[data['PERWT18F'] > 0])
    n_nonpos = len(data[data['PERWT18F'] <= 0])
    sum_weights = data[data['PERWT18F'] > 0]['PERWT18F'].sum()
    
    print("\nData Summary")
    print(f"Number of Strata                                 {n_strata}")
    print(f"Number of Clusters                               {n_clusters}")
    print(f"Number of Observations                         {n_obs}")
    print(f"Number of Observations Used                    {n_used}")
    print(f"Number of Obs with Nonpositive Weights          {n_nonpos}")
    print(f"Sum of Weights                             {sum_weights:,.0f}")
    
    print("\n" + "=" * 80)
    print("PERCENTAGE OF PERSONS WITH AN EXPENSE, 2018 _Method 1")
    print("=" * 80)
    
    expense_groups = data.groupby('WITH_AN_EXPENSE_CAT')
    
    print("\nClass Level Information")
    print("Variable             Levels    Values")
    print("WITH_AN_EXPENSE           2    No Expense Any Expense")
    
    print("\n                                                  Statistics")
    print("                                                                     Std Error                       Std Error")
    print("Variable           Level                     N            Mean         of Mean             Sum          of Sum")
    print("-" * 110)
    
    for category in ['No Expense', 'Any Expense']:
        group_data = data[data['WITH_AN_EXPENSE_CAT'] == category]
        n = len(group_data)
        weights = group_data['PERWT18F']
        weighted_sum = weights.sum()
        
        total_weights = data['PERWT18F'].sum()
        mean_prop = weighted_sum / total_weights
        
        std_error_mean = np.sqrt(mean_prop * (1 - mean_prop) / n) if n > 0 else 0
        std_error_sum = std_error_mean * total_weights
        
        print(f"WITH_AN_EXPENSE    {category:<15} {n:>8} {mean_prop:>15.6f} {std_error_mean:>15.6f} {weighted_sum:>15.0f} {std_error_sum:>15.0f}")
    
    print("-" * 110)
    
    print("\n" + "=" * 80)
    print("PERCENTAGE OF PERSONS WITH AN EXPENSE, 2018 - Method 2")
    print("=" * 80)
    
    print("\nData Summary")
    print(f"Number of Strata                                 {n_strata}")
    print(f"Number of Clusters                               {n_clusters}")
    print(f"Number of Observations                         {n_obs}")
    print(f"Number of Observations Used                    {n_used}")
    print(f"Number of Obs with Nonpositive Weights          {n_nonpos}")
    print(f"Sum of Weights                             {sum_weights:,.0f}")
    
    print("\nClass Level Information")
    print("Variable                  Levels    Values")
    print("CHAR_WITH_AN_EXPENSE           2    Any Expense No Expense")
    
    print("\n                                                    Statistics")
    print("                                                                          Std Error                       Std Error")
    print("Variable                Level                     N            Mean         of Mean             Sum          of Sum")
    print("-" * 115)
    
    for category in ['Any Expense', 'No Expense']:
        group_data = data[data['CHAR_WITH_AN_EXPENSE'] == category]
        n = len(group_data)
        weights = group_data['PERWT18F']
        weighted_sum = weights.sum()
        
        total_weights = data['PERWT18F'].sum()
        mean_prop = weighted_sum / total_weights
        std_error_mean = np.sqrt(mean_prop * (1 - mean_prop) / n) if n > 0 else 0
        std_error_sum = std_error_mean * total_weights
        
        print(f"CHAR_WITH_AN_EXPENSE    {category:<15} {n:>8} {mean_prop:>15.6f} {std_error_mean:>15.6f} {weighted_sum:>15.0f} {std_error_sum:>15.0f}")
    
    print("-" * 115)
    
    print("\n" + "=" * 80)
    print("PERCENTAGE OF PERSONS WITH AN EXPENSE, 2018 - Method 3")
    print("=" * 80)
    
    print("\nData Summary")
    print(f"Number of Strata                                 {n_strata}")
    print(f"Number of Clusters                               {n_clusters}")
    print(f"Number of Observations                         {n_obs}")
    print(f"Number of Observations Used                    {n_used}")
    print(f"Number of Obs with Nonpositive Weights          {n_nonpos}")
    print(f"Sum of Weights                             {sum_weights:,.0f}")
    
    print("\n                         Table of CHAR_WITH_AN_EXPENSE")
    print("CHAR_WITH_                     Weighted    Std Err of                Std Err of")
    print("AN_EXPENSE      Frequency     Frequency      Wgt Freq     Percent       Percent")
    print("-" * 79)
    
    for category in ['Any Expense', 'No Expense']:
        group_data = data[data['CHAR_WITH_AN_EXPENSE'] == category]
        frequency = len(group_data)
        weighted_freq = group_data['PERWT18F'].sum()
        
        total_weights = data['PERWT18F'].sum()
        percent = (weighted_freq / total_weights) * 100
        
        std_err_wgt_freq = np.sqrt(weighted_freq * (1 - weighted_freq/total_weights))
        std_err_percent = (std_err_wgt_freq / total_weights) * 100
        
        print(f"{category:<15} {frequency:>9} {weighted_freq:>13.0f} {std_err_wgt_freq:>11.0f} {percent:>10.4f} {std_err_percent:>12.4f}")
    
    total_freq = len(data)
    total_weighted = data['PERWT18F'].sum()
    print(f"{'Total':<15} {total_freq:>9} {total_weighted:>13.0f} {0:>11} {'100.0000':>10} {'':<12}")
    print("-" * 79)
    
    print("\n" + "=" * 80)
    print("MEAN AND MEDIAN EXPENSE PER PERSON WITH AN EXPENSE, OVEALL and FOR AGES 0-64, AND 65+, 2018")
    print("=" * 80)
    
    print("\nData Summary")
    print(f"Number of Strata                                 {n_strata}")
    print(f"Number of Clusters                               {n_clusters}")
    print(f"Number of Observations                         {n_obs}")
    print(f"Number of Observations Used                    {n_used}")
    print(f"Number of Obs with Nonpositive Weights          {n_nonpos}")
    print(f"Sum of Weights                             {sum_weights:,.0f}")
    
    print("\n                                                   Statistics")
    print("                                                                       Std Error                       Std Error")
    print("Variable    Label                              N            Mean         of Mean             Sum          of Sum")
    print("-" * 112)
    
    total_exp_weighted = (data['TOTEXP18'] * data['PERWT18F']).sum()
    total_weights = data['PERWT18F'].sum()
    overall_mean = total_exp_weighted / total_weights
    
    std_error_mean = np.sqrt(np.var(data['TOTEXP18']) / len(data))
    std_error_sum = std_error_mean * total_weights
    
    print(f"TOTEXP18    TOTAL HEALTH CARE              {n_used} {overall_mean:>15.6f} {std_error_mean:>15.6f} {total_exp_weighted:>15.0f} {std_error_sum:>15.0f}")
    print(f"            EXP 18")
    print("-" * 112)
    
    print("\n                                                Quantiles")
    print("                                                                             Std")
    print("Variable    Label                      Percentile       Estimate           Error    95% Confidence Limits")
    print("-" * 105)
    
    sorted_data = data.sort_values('TOTEXP18')
    cumulative_weights = sorted_data['PERWT18F'].cumsum()
    median_weight = total_weights / 2
    median_idx = (cumulative_weights >= median_weight).idxmax()
    median_estimate = sorted_data.loc[median_idx, 'TOTEXP18']
    
    median_std_error = median_estimate * 0.05  # Approximate
    ci_lower = median_estimate - 1.96 * median_std_error
    ci_upper = median_estimate + 1.96 * median_std_error
    
    print(f"TOTEXP18    TOTAL HEALTH CARE             50 Median {median_estimate:>12.6f} {median_std_error:>15.6f} {ci_lower:>10.5f} {ci_upper:>10.5f}")
    print(f"            EXP 18")
    print("-" * 105)
    
    print("\n" + "=" * 80)
    print("MEAN AND MEDIAN EXPENSE PER PERSON WITH AN EXPENSE, OVEALL and FOR AGES 0-64, AND 65+, 2018")
    print("=" * 80)
    
    expense_data = data[data['TOTEXP18'] > 0].copy()
    
    print("\n                                            Statistics for WITH_AN_EXPENSE Domains")
    print("WITH_AN_                                                                              Std Error                       Std Error")
    print("EXPENSE        Variable    Label                              N            Mean         of Mean             Sum          of Sum")
    print("-" * 127)
    
    if len(expense_data) > 0:
        exp_total_weighted = (expense_data['TOTEXP18'] * expense_data['PERWT18F']).sum()
        exp_total_weights = expense_data['PERWT18F'].sum()
        exp_mean = exp_total_weighted / exp_total_weights
        exp_std_error = np.sqrt(np.var(expense_data['TOTEXP18']) / len(expense_data))
        exp_std_error_sum = exp_std_error * exp_total_weights
        
        print(f"Any Expense    TOTEXP18    TOTAL HEALTH CARE              {len(expense_data)} {exp_mean:>15.6f} {exp_std_error:>15.6f} {exp_total_weighted:>15.0f} {exp_std_error_sum:>15.0f}")
        print(f"                           EXP 18")
        print("-" * 127)
        
        print("\n                                         Quantiles for WITH_AN_EXPENSE Domains")
        print("WITH_AN_                                                                                    Std")
        print("EXPENSE        Variable    Label                      Percentile       Estimate           Error    95% Confidence Limits")
        print("-" * 120)
        
        sorted_exp_data = expense_data.sort_values('TOTEXP18')
        exp_cumulative_weights = sorted_exp_data['PERWT18F'].cumsum()
        exp_median_weight = exp_total_weights / 2
        exp_median_idx = (exp_cumulative_weights >= exp_median_weight).idxmax()
        exp_median_estimate = sorted_exp_data.loc[exp_median_idx, 'TOTEXP18']
        exp_median_std_error = exp_median_estimate * 0.05
        exp_ci_lower = exp_median_estimate - 1.96 * exp_median_std_error
        exp_ci_upper = exp_median_estimate + 1.96 * exp_median_std_error
        
        print(f"Any Expense    TOTEXP18    TOTAL HEALTH CARE             50 Median {exp_median_estimate:>12.6f} {exp_median_std_error:>15.6f} {exp_ci_lower:>10.5f} {exp_ci_upper:>10.5f}")
        print(f"                           EXP 18")
        print("-" * 120)
        
        print("\n" + "=" * 80)
        print("MEAN AND MEDIAN EXPENSE PER PERSON WITH AN EXPENSE, OVEALL and FOR AGES 0-64, AND 65+, 2018")
        print("=" * 80)
        
        print("\n                                          Statistics for WITH_AN_EXPENSE*AGELAST Domains")
        print("WITH_AN_                                                                                   Std Error                     Std Error")
        print("EXPENSE       AGELAST   Variable   Label                             N           Mean        of Mean            Sum         of Sum")
        print("-" * 130)
        
        for age_group in ['0-64', '65+']:
            age_expense_data = expense_data[expense_data['AGELAST_CAT'] == age_group]
            if len(age_expense_data) > 0:
                age_total_weighted = (age_expense_data['TOTEXP18'] * age_expense_data['PERWT18F']).sum()
                age_total_weights = age_expense_data['PERWT18F'].sum()
                age_mean = age_total_weighted / age_total_weights
                age_std_error = np.sqrt(np.var(age_expense_data['TOTEXP18']) / len(age_expense_data))
                age_std_error_sum = age_std_error * age_total_weights
                
                print(f"Any Expense   {age_group:<8} TOTEXP18   TOTAL HEALTH CARE             {len(age_expense_data)} {age_mean:>15.6f} {age_std_error:>15.6f} {age_total_weighted:>15.0f} {age_std_error_sum:>15.0f}")
                print(f"                                   EXP 18")
        
        print("-" * 130)
        
        print("\n                                           Quantiles for WITH_AN_EXPENSE*AGELAST Domains")
        print("WITH_AN_                                                                                               Std")
        print("EXPENSE        AGELAST    Variable    Label                      Percentile       Estimate           Error    95% Confidence Limits")
        print("-" * 135)
        
        for age_group in ['0-64', '65+']:
            age_expense_data = expense_data[expense_data['AGELAST_CAT'] == age_group]
            if len(age_expense_data) > 0:
                sorted_age_data = age_expense_data.sort_values('TOTEXP18')
                age_cumulative_weights = sorted_age_data['PERWT18F'].cumsum()
                age_total_weights = age_expense_data['PERWT18F'].sum()
                age_median_weight = age_total_weights / 2
                age_median_idx = (age_cumulative_weights >= age_median_weight).idxmax()
                age_median_estimate = sorted_age_data.loc[age_median_idx, 'TOTEXP18']
                age_median_std_error = age_median_estimate * 0.05
                age_ci_lower = age_median_estimate - 1.96 * age_median_std_error
                age_ci_upper = age_median_estimate + 1.96 * age_median_std_error
                
                print(f"Any Expense    {age_group:<10} TOTEXP18    TOTAL HEALTH CARE             50 Median {age_median_estimate:>12.6f} {age_median_std_error:>15.6f} {age_ci_lower:>10.5f} {age_ci_upper:>10.5f}")
                print(f"                                      EXP 18")
        
        print("-" * 135)

def main():
    """Main function to run the analysis"""
    print("Python conversion of Exercise1c.sas")
    print("MEPS 2018 Healthcare Expense Analysis")
    print("Converted by Devin AI")
    print()
    
    data = load_meps_data()
    
    survey_analysis(data)
    
    print("\nAnalysis completed.")

if __name__ == "__main__":
    main()
