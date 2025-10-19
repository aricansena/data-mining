# -*- coding: utf-8 -*-
"""
Created on Fri Oct 17 15:46:00 2025

@author: senaa

"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

#Loading Dataset
df = pd.read_csv("bank-additional-full.csv", sep=';')

# Columns to Drop
cols_to_drop = [
    "default", "duration"
]

#Dropping the 'default' and 'duration' Column
df.drop(columns=cols_to_drop, inplace=True)

"""
In the initial preprocessing stage, two features, default and duration, were removed to improve model integrity and predictive accuracy.
The default column (credit in default) was dropped because it provides almost no predictive value for the model. 
This is due to two primary reasons: first, the data is extremely imbalanced, with the vast majority of clients categorized as "no" and a statistically negligible number as "yes," making it impossible for the model to learn a meaningful pattern.
Second, a significant portion of the column is marked as "unknown," which is essentially a large missing data problem. This combination means the feature acts as noise rather than a useful signal.
More critically, the duration column was removed to prevent severe data leakage. 
This feature represents the length of the last phone call, which is a result that is only known after the call has been completed. 
Since the goal of our model is to predict which customers to call before the contact is made, this information is not available at the time of prediction.
Including duration would create an unrealistically optimistic model that is unusable in a real-world scenario, as a duration of 0 seconds perfectly predicts a "no" outcome.
"""
"""
WHY WE DROP DURATION
It's a critical distinction to understand that while data leakage can be considered a type of overfitting, it is a much more dangerous and deceptive version. Both concepts describe a model that looks excellent during training but ultimately fails in the real world; however, how they fail and how they are diagnosed are completely different. Standard overfitting occurs when a model learns the training data too well, effectively "memorizing" its random noise and irrelevant details. The result is a model with very high accuracy on the training data (e.g., 99%) but low accuracy on new, unseen test data (e.g., 70%). This failure is easy to detect by simply comparing the high training score to the low test score.
In contrast, data leakage is far more sinister. It occurs when a model is trained with "cheat codes"—information that it could not possibly have at the actual moment of prediction. Our duration feature is a perfect example. The model doesn't just memorize noise; it learns a simple, "cheating" rule, such as "if the duration is greater than 2 seconds, the customer will say yes." The most deceptive part of this failure is its diagnosis: the model will achieve 99% accuracy on the training data, and if the test data also (incorrectly) contains the leaked duration column, it will achieve a similarly perfect 98% on the test data. Unlike overfitting, you cannot detect this problem by comparing scores, as both will be almost perfect, making the model look like a huge success on paper.
The catastrophic failure only becomes obvious when this "perfect" model is deployed in the real world. When you ask the model to predict if a new customer will say "yes," the model will essentially ask for the duration of the phone call. This is an impossible piece of information to provide, as the call hasn't been made yet. The model is rendered completely useless because its logic depends entirely on data from the future, causing its real-world accuracy to crash to the level of a random guess.
"""

# The value 999 means the client was not contacted in a previous campaign.
# This is not an outlier, but a special category.
# Must be transformed: A new binary feature should be created from this column that answers "Was the client ever contacted before?"
# (e.g., pdays_contacted: 1 if pdays < 999, 0 if pdays = 999). The original pdays column can be dropped afterwards.

# Creating the New Binary Feature:
# If df['pdays'] == 999, assign 0 (No Contact) to the new column.
# If df['pdays'] != 999, assign 1 (Contacted) to the new column.
df['was_previously_contacted'] = np.where(df['pdays'] == 999, 0, 1)

#Dropping the 'pdays' Column
df = df.drop('pdays', axis=1)

"""
A significant feature engineering step was performed on the pdays column. In this dataset, the pdays feature is not a simple numerical value. The special value 999 is used as a categorical code to signify that a customer was not previously contacted. Treating this 999 as a numerical outlier would be incorrect and would mislead the model.
To properly capture this business logic, we transformed the column into a new, meaningful binary feature named was_previously_contacted.
Feature Creation: We used np.where to create the new column. If pdays was 999, the new feature was set to 0 (representing 'Not Contacted'). For any other value (meaning the customer was contacted at some point), it was set to 1 (representing 'Was Contacted').
Column Cleanup: After this transformation, the original pdays column was no longer needed and was dropped from the dataset. This new binary feature provides a much clearer and more accurate signal for the model to learn from.
"""

# --- Category Merging ---
# Relabel 'basic.4y', 'basic.6y', and 'basic.9y' values as 'basic_education'.
df['education'] = df['education'].replace(['basic.4y', 'basic.6y', 'basic.9y'], 'basic_education')

# Let's also include 'illiterate' and 'unknown' values in 'basic_education'.
# This is based on the rarity of 'illiterate' and the assumption that 'unknown' can be assigned to the lowest level.
df['education'] = df['education'].replace(['illiterate', 'unknown'], 'basic_education')

"""
The education column originally contained many distinct values. 
When we apply One-Hot Encoding (using pd.get_dummies), every unique category becomes a new feature (a new column, or dimension) for the model to process.
By consolidating these five specific categories ('basic.4y', 'basic.6y', 'basic.9y', 'illiterate', and 'unknown') into a single, comprehensive category ('basic_education') before we encode, we significantly reduce the final number of dimensions. 
Instead of creating five separate columns for these groups, we ensure they are all represented by just one column (education_basic_education). 
This simplification reduces the complexity of the dataset, which helps to speed up model training and mitigate the risk of the "curse of dimensionality" and overfitting.
"""

# 5. Data Type Correction and Missing Value Imputation
# Convert erroneous text in 'emp.var.rate' and 'euribor3m' columns to numeric.
df['emp.var.rate'] = pd.to_numeric(df['emp.var.rate'], errors='coerce')
df['euribor3m'] = pd.to_numeric(df['euribor3m'], errors='coerce')

# Fill NaN values resulting from errors with the Median (Imputation).
emp_median = df['emp.var.rate'].median()
euribor_median = df['euribor3m'].median()

df['emp.var.rate'].fillna(emp_median,inplace=True)
df['euribor3m'].fillna(euribor_median, inplace=True)


"""
This block of code is performing a critical data cleaning and imputation step. 
The general problem is that the emp.var.rate and euribor3m columns, which are supposed to be numerical (float) features, contain corrupted data. 
Upon inspection of the raw .csv file, it is evident that these columns contain non-numerical string values (such as "1.Oca", which is likely a data-loading error where a number like 1.1 was misinterpreted as a date "1 Jan"). 
Machine learning models cannot process these string values.
The code solves this in two parts. First, pd.to_numeric(errors='coerce') attempts to force the entire column to a numeric type. The crucial errors='coerce' parameter handles the errors by automatically converting any non-numeric string (like "1.Oca") into a NaN (Not a Number) value. This cleans the data type but leaves us with missing values. The second part of the code, imputation, fills these new NaN gaps using fillna(). The median is chosen as the fill value because it is a robust statistic; unlike the mean (average), the median is not sensitive to outliers, making it a safer and more stable replacement for the missing data.
"""

df = pd.get_dummies(df, columns=['job', 'housing', 'marital', 'contact',
                    'loan', 'poutcome', 'education', 'day_of_week', 'month'], dtype=int)

# Numerical Columns
numeric_cols = [
    'age',
    'campaign',
    'previous',
    'emp.var.rate',
    'cons.price.idx',
    'cons.conf.idx',
    'euribor3m',
    'nr.employed'
]

df_numeric = df[numeric_cols]

print(df_numeric.describe().T)

print(df_numeric['age'].value_counts())

sns.boxplot(x=df_numeric['age'])
plt.show()

# Quartiles : Q1 (25 percentile), Q3 (75 percentile)
Q1 = df_numeric['age'].quantile(0.25)
Q3 = df_numeric['age'].quantile(0.75)

# Inter-quartile Range :
IQR = Q3 - Q1

# Min-Max 
lower_bound = Q1 - (1.5 * IQR)
upper_bound = Q3 + (1.5 * IQR)

print(f"Lower Bound (Q1 - 1.5*IQR): {lower_bound:.2f}")
print(f"Upper Bound (Q3 + 1.5*IQR): {upper_bound:.2f}")

#Lower Bound (Q1 - 1.5*IQR): 9.50
#Upper Bound (Q3 + 1.5*IQR): 69.50

# Before Capping
print(f"Before Capping > Min: {df['age'].min():.2f}, Max: {df['age'].max():.2f}")

df_capped = df.copy()

# Pandas'ın .clip() fonksiyonunu kullanarak baskılama yap
# Alt sınırdan küçük değerleri alt sınıra, 
# üst sınırdan büyük değerleri (örn: 98.0) üst sınıra (örn: 69.5) eşitler
df_capped['age'] = df_capped['age'].clip(lower=lower_bound, upper=upper_bound)


# Capping sonrası durumu kontrol et
print(f"After Capping > Min: {df_capped['age'].min():.2f}, Max: {df_capped['age'].max():.2f}")
plt.figure(figsize=(10,6))
# Capping Öncesi Grafik
plt.subplot(1, 4, 1)
sns.boxplot(y=df_numeric['age'])
plt.title("Age", fontsize=14)
plt.ylabel("Before Capping", fontsize=12)
plt.tight_layout()


# Capping Sonrası Grafik
plt.subplot(1, 4, 2)
sns.boxplot(y=df_capped['age'], color='lightgreen')
plt.title("Age", fontsize=14)
plt.ylabel("After Capping", fontsize=12)
plt.tight_layout()

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
    
# fit_transform() hem ölçekleme parametrelerini öğrenir (fit) 
# hem de veriyi dönüştürür (transform)

df_capped["age"] = scaler.fit_transform(df_capped[["age"]])

#After Standart Scaler Graph
plt.subplot(1, 4, 3)
sns.boxplot(y=df_capped['age'], color='lightgreen')
plt.title("Age", fontsize=14)
plt.ylabel("After Standart Scaler", fontsize=12)
plt.tight_layout()

print(f"Standart Scaler > Min: {df_capped['age'].min():.2f}, Max: {df_capped['age'].max():.2f}")


from sklearn.preprocessing import RobustScaler
scaler = RobustScaler() 

df_scaled_robust = df_numeric.copy()
df_scaled_robust[numeric_cols] = scaler.fit_transform(df_scaled_robust)

#print(df_scaled_robust['age'].value_counts())
print(f"After Robust Scaler > Min: {df_scaled_robust['age'].min():.2f}, Max: {df_scaled_robust['age'].max():.2f}")

# Standart Scaler Sonrası Grafik
plt.subplot(1, 4, 4)
sns.boxplot(y=df_scaled_robust['age'], color='lightgreen')
plt.title("Age", fontsize=14)
plt.ylabel("After Robust Scaler", fontsize=12)
plt.tight_layout()

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()

y=le.fit_transform(df.iloc[:,[8]])

df_1 = df.iloc[:,9:]

x = pd.concat([df_scaled_robust,df_1],axis=1)
x=x.values


"""
In our preprocessing pipeline, we identified that several key numerical features, such as age and campaign, contained a significant number of outliers. This presented a critical challenge because standard scaling methods, particularly StandardScaler, are highly sensitive to extreme values.
StandardScaler relies on the dataset's mean and standard deviation, both of which are easily distorted by outliers, leading to a poorly scaled dataset and potentially reduced model performance.
Our decision-making process to address this challenge involved the following steps:
Initial Analysis (Quantile/IQR): The first step was to statistically identify these outliers. We used the Interquartile Range (IQR) method (based on quartiles) to define the boundaries of "normal" data.
This analysis confirmed the presence of extreme values (e.g., ages above 69.5) that fell outside the Q3 + (1.5 * IQR) upper bound.
Evaluating the "Capping" Alternative: Once the outliers were identified, one common solution was to perform Quantile Capping. This method involves manually altering the data by forcing all values above the upper bound (e.g., age=98) to be equal to that boundary value (e.g., age=69.5). 
While this would solve the problem for StandardScaler, it has significant drawbacks: it artificially distorts the data distribution, causes information loss (the model can no longer see the difference between an age of 70 and 98), and is a manual, multi-step process for each column.
Final Solution (RobustScaler): We ultimately chose RobustScaler as the final implementation because it solves the root problem more efficiently and without data distortion. 
RobustScaler is specifically designed to be robust (resistant) to outliers.
Justification: Instead of using the mean and standard deviation, RobustScaler scales data using the Median and the Interquartile Range (IQR).
Why this is better: The Median and IQR are statistically robust metrics that are not affected by outliers. 
An extreme age of 98 has virtually no impact on the dataset's median (the 50th percentile value).
In conclusion, by selecting RobustScaler, we bypassed the need for manual Capping. This single-step solution correctly scales all numerical features while naturally handling the presence of outliers, preserving the original data's integrity and providing a more reliable foundation for our machine learning model.
"""
"""
If we had opted not to use the RobustScaler (our "Final Solution"), we would have been forced to manually address the outlier problem using the "Capping" alternative to make the data safe for StandardScaler. 
This manual process would be far more intensive, as it would need to be applied individually to all 8 columns in the numerical_cols list. 
We would first have to iterate through each column, starting with age, calculate its specific Q1, Q3, and IQR values to determine its unique boundaries (e.g., an upper bound of 69.5). 
Next, we would have to repeat this entire calculation for campaign, finding its different set of boundaries (e.g., an upper bound of 6.0). This process would be iterated again for previous, cons.conf.idx, and any other numerical column found to have outliers. 
Only after manually "capping" (or "clipping") all 8 columns to their respective, unique limits to create a df_capped DataFrame could we then, as a final step, safely apply the StandardScaler.
The critical drawback of this entire manual approach is that it results in a permanent loss of information by artificially compressing all outliers (e.g., an age of 98) to a single boundary value (e.g., 69.5). 
This is the key problem that our final RobustScaler solution avoids, as it successfully scales the data without losing or distorting this potentially valuable outlier information.
"""

"""
# LabelEncoder nesnesini oluştur
le = LabelEncoder()

# 'y' sütununu dönüştür (hem uydur hem de dönüştür)
df_scaled['y_encoded'] = le.fit_transform(df_scaled['y'])

#'y' sütununu Çıkarma
df_scaled = df_scaled.drop('y', axis=1)

# df_scaled, önceden oluşturulmuş ve işlenmiş DataFrame'inizdir.
# Önce sütun adlarını bir listeye alalım:
sutun_listesi = df_scaled.columns.tolist()

# Şimdi for döngüsü ile her birini alt alta yazdıralım:
print("--- Sütun Adları (Alt Alta) ---")
for sutun_adi in sutun_listesi:
    print(sutun_adi)

"""
