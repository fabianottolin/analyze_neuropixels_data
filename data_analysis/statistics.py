import numpy as np
import pandas as pd
from typing import Literal
from scipy.stats import wilcoxon, chi2, friedmanchisquare
from statsmodels.stats.contingency_tables import mcnemar

from data_classes import TestResults

def compare_nominal_data(all_unit_ids, units_a, units_b, method: Literal["mcnemar"], **kwargs):
    # TODO: change variable names to be more general
    """
    Compare two sets of nominal data (e.g.: responsive vs. non-responsive units) using specified method.
    
    ------ Parameters ------
    all_unit_ids
    units_a
        Units in condition a
    units_b
        Units in condition b
    method: str
        "mcnemar" -> for paired nominal data
            If (counts in a + counts in b) < 25, exact test will be used, otherwise chi-squared approximation. Can be overridden by providing "exact" in kwargs.
        "chi2" -> for unpaired nominal data & large enough sample sizes
        "fishers_exact_test" -> for unpaired nominal data & small sample sizes (n<5 per cell)

    ------ Returns ------
    test_statistic
    p_value
    """

    units_a_bool = np.isin(all_unit_ids, units_a)
    units_b_bool = np.isin(all_unit_ids, units_b)

    match method:
        case "mcnemar":
            counts_a = np.sum(units_a_bool & units_b_bool)  # counts in both
            counts_b = np.sum(units_a_bool & ~units_b_bool) # counts in a only
            counts_c = np.sum(~units_a_bool & units_b_bool) # counts in b only
            counts_d = np.sum(~units_a_bool & ~units_b_bool) # counts in neither
            mc_nemar_table = np.array([[counts_a, counts_b], [counts_c, counts_d]]) # square contingency table
            exact = kwargs.pop("exact", (counts_b + counts_c) < 25) # if exact not provided in kwargs and b + c < 25 use exact test (assumptions mc_nemar)
            result = mcnemar(mc_nemar_table, exact = exact, **kwargs)
            return result.statistic, result.pvalue
        
        case "chi2":
            print("Chi-squared test not implemented yet.")
        
        case "fishers_exact_test":
            print("Fisher's exact test not implemented yet.")

        case _:
            raise ValueError(f"Unsupported method: {method}. Available mehtods are: 'mcnemar'")
        

def GLM_likelihood_ratio_test(full_result, reduced_result):
    """
    Likelihood ratio test (Wilks, 1938) for generalized linear models
    D = -2*(l_reduced - l_full) ~ chi2k
    """
    lr_df = (reduced_result.df_resid - full_result.df_resid)
    lr_stat = -2*(reduced_result.llf - full_result.llf)
    lr_p_value = chi2.sf(lr_stat, lr_df)

    return lr_stat, lr_p_value, lr_df


def compare_paired(comparison_df: pd.DataFrame, test, effect_size_measure = "median_difference", verbose = True, **kwargs):
    """
    comparison_df: pandas.DataFrame
        Rows are observations (len(comparison_df) = N), columns are conditions
    """
    match test:
        case "wilcoxon":
            if len(comparison_df.columns) != 2:
                raise ValueError("Wilcoxon test requires exactly two conditions (columns) in comparison_df.")
            a, b = comparison_df.to_numpy().T
            difference = b - a
            if np.all(difference == 0):
                print("All differences are zero")
                return None # change?
            else:
                stat, p_value = wilcoxon(difference, **kwargs) # returns statisitc, p value
                if verbose:
                    print(f"Wilcoxon test: p = {p_value:.4f}, median difference = {np.median(difference):.4f}, N = {len(comparison_df)}")
                effect_size = np.median(difference) # TODO: implement get_effect_size(effect_size_measure)
                return TestResults(test=test, p_value=p_value, statistic=stat, n=len(comparison_df), effect_size=effect_size, effect_size_measure=effect_size_measure)
        case "friedmann":
            if len(comparison_df.columns) < 2:
                raise ValueError("Friedman test requires at least two conditions (columns) in comparison_df.")
            stat, p_value = friedmanchisquare(*[comparison_df[col] for col in comparison_df.columns])
            if verbose:
                print(f"Friedman test: p = {p_value:.4f}, statistic = {stat:.4f}, N = {len(comparison_df)}")
            return TestResults(test=test, p_value=p_value, statistic=stat, n=len(comparison_df))
        case _:
            raise ValueError(f"Test {test} not implemented. Please choose 'wilcoxon' or 'friedmann'.")