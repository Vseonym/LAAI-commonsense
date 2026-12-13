from scipy.stats import binomtest

positive_flips = 2
negative_flips = 1

p_value = binomtest(
    positive_flips,
    positive_flips + negative_flips,
    p=0.5,
    alternative="two-sided"
).pvalue

print(p_value)