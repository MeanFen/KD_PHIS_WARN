import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('meajor_cleaned_preprocessed.csv')
print(df['body'].head())