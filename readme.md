# MLB Pitching Analysis


## Introduction

By Emmie Riendeau 
In Major League Baseball, pitching effectiveness is
often evaluated through velocity, despite the many other factors that
contribute to a successful pitch. Using 2024 MLB Statcast data, this
project explores what makes a pitch effective in a two-strike count. The
analysis focuses on fastball velocity, pitch selection, and arm angle
before incorporating multiple pitch characteristics into a predictive
model. The objective is to identify patterns in pitching performance,
challenge the emphasis placed on velocity, and explore how baseball
analytics can inform more effective pitching strategies.

## Data Preparation and Cleaning

Pandas and NumPy were imported for data manipulation and numerical
calculations, while Matplotlib and Seaborn were used for data
visualization. The dataset was examined for missing values and filtered
to include relevant pitch characteristics and pitches thrown in
two-strike counts. Missing values were removed as needed for each
analysis to maintain data quality while retaining as many observations
as possible.

``` python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import zipfile

with zipfile.ZipFile(r"C:\Users\emmie\Downloads\nwds-k.zip") as data:
    print(data.namelist())
    df = pd.read_csv(data.open("train.csv"))
    print(df.head())
print(df.shape)
print(df.columns)
df.info()
print(df.describe())
print(df["pitch_type"].value_counts())
print(df["k"].value_counts())
print(df.isnull().sum())

print(df.duplicated().sum())

pitches = df[df["strikes"] == 2].copy()

pitches = pitches.dropna(subset=["pitch_type", "release_speed", "k"])

print(pitches.shape)

print(pitches.isnull().sum())

print(pitches["k"].value_counts())

pitches.head()
sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 12
```

    ['sample_solution.csv', 'test.csv', 'train.csv']
       index pitch_type       pitch_name  on_3b  on_2b  on_1b  inning  \
    0      0         SL           Slider  False   True  False       8   
    1      1         FF  4-Seam Fastball  False   True  False       4   
    2      2         SL           Slider  False  False  False       7   
    3      3         SL           Slider   True  False   True       2   
    4      4         SI           Sinker  False   True   True       7   

      inning_topbot  outs_when_up  balls  ...  release_speed  release_pos_x  \
    0           Top             0      0  ...           92.0          -2.77   
    1           Top             2      3  ...           96.1           1.90   
    2           Top             1      1  ...           87.7          -1.84   
    3           Bot             2      0  ...           87.0          -1.22   
    4           Top             2      0  ...           93.0           1.81   

      release_extension release_pos_z  release_spin_rate  spin_axis  bat_speed  \
    0               6.2          6.50             2461.0      183.0        NaN   
    1               6.8          6.71             2452.0      158.0       65.6   
    2               5.9          5.14             2883.0       46.0        NaN   
    3               6.4          5.50             2257.0      176.0        NaN   
    4               6.5          5.39             2229.0      129.0        NaN   

       swing_length  is_strike  k  
    0           NaN          0  0  
    1           6.1          0  0  
    2           NaN          0  0  
    3           NaN          0  0  
    4           NaN          0  0  

    [5 rows x 29 columns]
    (666512, 29)
    Index(['index', 'pitch_type', 'pitch_name', 'on_3b', 'on_2b', 'on_1b',
           'inning', 'inning_topbot', 'outs_when_up', 'balls', 'strikes',
           'n_thruorder_pitcher', 'stand', 'p_throws', 'sz_top', 'sz_bot', 'pfx_x',
           'pfx_z', 'arm_angle', 'release_speed', 'release_pos_x',
           'release_extension', 'release_pos_z', 'release_spin_rate', 'spin_axis',
           'bat_speed', 'swing_length', 'is_strike', 'k'],
          dtype='str')
    <class 'pandas.DataFrame'>
    RangeIndex: 666512 entries, 0 to 666511
    Data columns (total 29 columns):
     #   Column               Non-Null Count   Dtype  
    ---  ------               --------------   -----  
     0   index                666512 non-null  int64  
     1   pitch_type           666512 non-null  str    
     2   pitch_name           666512 non-null  str    
     3   on_3b                666512 non-null  bool   
     4   on_2b                666512 non-null  bool   
     5   on_1b                666512 non-null  bool   
     6   inning               666512 non-null  int64  
     7   inning_topbot        666512 non-null  str    
     8   outs_when_up         666512 non-null  int64  
     9   balls                666512 non-null  int64  
     10  strikes              666512 non-null  int64  
     11  n_thruorder_pitcher  666512 non-null  int64  
     12  stand                666512 non-null  str    
     13  p_throws             666512 non-null  str    
     14  sz_top               666512 non-null  float64
     15  sz_bot               666512 non-null  float64
     16  pfx_x                666512 non-null  float64
     17  pfx_z                666512 non-null  float64
     18  arm_angle            666512 non-null  float64
     19  release_speed        666512 non-null  float64
     20  release_pos_x        666512 non-null  float64
     21  release_extension    666512 non-null  float64
     22  release_pos_z        666512 non-null  float64
     23  release_spin_rate    666512 non-null  float64
     24  spin_axis            666512 non-null  float64
     25  bat_speed            293314 non-null  float64
     26  swing_length         293314 non-null  float64
     27  is_strike            666512 non-null  int64  
     28  k                    666512 non-null  int64  
    dtypes: bool(3), float64(13), int64(8), str(5)
    memory usage: 134.1 MB
                   index         inning   outs_when_up          balls  \
    count  666512.000000  666512.000000  666512.000000  666512.000000   
    mean   358239.770087       4.954358       0.981544       0.834564   
    std    206830.124953       2.596927       0.817522       0.950705   
    min         0.000000       1.000000       0.000000       0.000000   
    25%    179193.750000       3.000000       0.000000       0.000000   
    50%    358138.500000       5.000000       1.000000       1.000000   
    75%    537407.250000       7.000000       2.000000       1.000000   
    max    716511.000000      14.000000       2.000000       4.000000   

                 strikes  n_thruorder_pitcher         sz_top         sz_bot  \
    count  666512.000000        666512.000000  666512.000000  666512.000000   
    mean        0.825898             1.485504       3.408046       1.600691   
    std         0.801784             0.708286       0.191748       0.112557   
    min         0.000000             1.000000       2.520000       1.000000   
    25%         0.000000             1.000000       3.280000       1.530000   
    50%         1.000000             1.000000       3.410000       1.600000   
    75%         1.000000             2.000000       3.530000       1.670000   
    max         2.000000             4.000000       4.280000       2.140000   

                   pfx_x          pfx_z  ...  release_speed  release_pos_x  \
    count  666512.000000  666512.000000  ...  666512.000000  666512.000000   
    mean       -0.102157       0.593479  ...      89.183666      -0.826769   
    std         0.898520       0.703524  ...       5.977412       1.874052   
    min        -2.950000      -1.980000  ...      31.900000      -4.730000   
    25%        -0.880000       0.140000  ...      84.900000      -2.140000   
    50%        -0.160000       0.630000  ...      90.100000      -1.510000   
    75%         0.620000       1.200000  ...      94.000000       0.850000   
    max         2.400000       2.310000  ...     105.500000       4.620000   

           release_extension  release_pos_z  release_spin_rate      spin_axis  \
    count      666512.000000  666512.000000      666512.000000  666512.000000   
    mean            6.457216       5.759764        2256.465486     175.955380   
    std             0.456396       0.527180         359.504981      72.303606   
    min             3.200000       0.790000          14.000000       0.000000   
    25%             6.200000       5.490000        2104.000000     129.000000   
    50%             6.500000       5.800000        2288.000000     200.000000   
    75%             6.700000       6.080000        2464.000000     224.000000   
    max             8.700000       8.060000        3578.000000     360.000000   

               bat_speed   swing_length      is_strike              k  
    count  293314.000000  293314.000000  666512.000000  666512.000000  
    mean       69.567834       7.219937       0.471754       0.047818  
    std         9.001631       1.001558       0.499202       0.213380  
    min         0.900000       0.300000       0.000000       0.000000  
    25%        67.100000       6.700000       0.000000       0.000000  
    50%        71.000000       7.300000       0.000000       0.000000  
    75%        74.300000       7.900000       1.000000       0.000000  
    max        88.000000      12.000000       1.000000       1.000000  

    [8 rows x 21 columns]
    pitch_type
    FF    212118
    SI    108371
    SL    104761
    CH     67743
    FC     55481
    CU     43051
    ST     39853
    FS     19469
    KC     10850
    SV      2451
    KN       829
    FA       602
    EP       555
    SC       169
    FO       143
    PO        48
    CS        18
    Name: count, dtype: int64
    k
    0    634641
    1     31871
    Name: count, dtype: int64
    index                       0
    pitch_type                  0
    pitch_name                  0
    on_3b                       0
    on_2b                       0
    on_1b                       0
    inning                      0
    inning_topbot               0
    outs_when_up                0
    balls                       0
    strikes                     0
    n_thruorder_pitcher         0
    stand                       0
    p_throws                    0
    sz_top                      0
    sz_bot                      0
    pfx_x                       0
    pfx_z                       0
    arm_angle                   0
    release_speed               0
    release_pos_x               0
    release_extension           0
    release_pos_z               0
    release_spin_rate           0
    spin_axis                   0
    bat_speed              373198
    swing_length           373198
    is_strike                   0
    k                           0
    dtype: int64
    0
    (166317, 29)
    index                      0
    pitch_type                 0
    pitch_name                 0
    on_3b                      0
    on_2b                      0
    on_1b                      0
    inning                     0
    inning_topbot              0
    outs_when_up               0
    balls                      0
    strikes                    0
    n_thruorder_pitcher        0
    stand                      0
    p_throws                   0
    sz_top                     0
    sz_bot                     0
    pfx_x                      0
    pfx_z                      0
    arm_angle                  0
    release_speed              0
    release_pos_x              0
    release_extension          0
    release_pos_z              0
    release_spin_rate          0
    spin_axis                  0
    bat_speed              72931
    swing_length           72931
    is_strike                  0
    k                          0
    dtype: int64
    k
    0    134446
    1     31871
    Name: count, dtype: int64

## Question 1: Does Fastball Velocity Influence Strikeout Effectiveness?

This analysis examines the relationship between fastball velocity and
strikeout effectiveness to determine whether throwing harder increases
the likelihood of a strikeout.

``` python
fastballs = pitches[pitches["pitch_type"] == "FF"].copy()

print(fastballs.shape)
print(fastballs["release_speed"].describe())

overall_rate = fastballs["k"].mean() * 100

print("Overall Strikeout Percentage:", round(overall_rate, 2))


plt.figure(figsize=(10, 6))

sns.histplot(
    data=fastballs,
    x="release_speed",
    bins=30,
    kde=True,
    color="steelblue"
)

plt.title("Distribution of Four-Seam Fastball Velocity")
plt.xlabel("Velocity (MPH)")
plt.ylabel("Number of Pitches")
plt.show()
```

    (52912, 29)
    count    52912.000000
    mean        94.791737
    std          2.413147
    min         82.700000
    25%         93.200000
    50%         94.800000
    75%         96.400000
    max        105.500000
    Name: release_speed, dtype: float64
    Overall Strikeout Percentage: 18.29

![](readme_files/figure-commonmark/cell-3-output-2.png)

``` python
fastballs["velocity"]=fastballs["release_speed"].round()
velocity_heatmap = fastballs.pivot_table(
    index="velocity",
    columns="balls",
    values="k",
    aggfunc="mean"
) * 100

heatmap_counts = fastballs.pivot_table(
    index="velocity",
    columns="balls",
    values="k",
    aggfunc="count"
)

velocity_heatmap = velocity_heatmap.where(heatmap_counts >= 100)

velocity_heatmap = velocity_heatmap.dropna(how="all")

velocity_heatmap = velocity_heatmap.sort_index(ascending=False)

plt.figure(figsize=(9, 10))

sns.heatmap(
    velocity_heatmap,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Strikeout Percentage (%)"}
)

plt.title("Strikeout Effectiveness by Velocity and Count")
plt.xlabel("Number of Balls (Two Strikes)")
plt.ylabel("Velocity (MPH)")
plt.show()


print("Correlation Between Velocity and Strikeouts:")

print(fastballs[["release_speed", "k"]].corr())

velocity_summary = fastballs.groupby("velocity")["k"].mean() * 100

velocity_summary = velocity_summary.reset_index()

velocity_summary.columns = ["velocity", "strikeout_pct"]

print("Most Effective Fastball Velocities:")

print(velocity_summary.sort_values(
    "strikeout_pct", ascending=False
).head(5))

print("Least Effective Fastball Velocities:")

print(velocity_summary.sort_values(
    "strikeout_pct", ascending=True
).head(5))
```

![](readme_files/figure-commonmark/cell-4-output-1.png)

    Correlation Between Velocity and Strikeouts:
                   release_speed         k
    release_speed       1.000000  0.046254
    k                   0.046254  1.000000
    Most Effective Fastball Velocities:
        velocity  strikeout_pct
    23     106.0     100.000000
    22     105.0      50.000000
    20     103.0      28.571429
    18     101.0      27.099237
    19     102.0      27.007299
    Least Effective Fastball Velocities:
       velocity  strikeout_pct
    0      83.0       0.000000
    1      84.0       0.000000
    3      86.0      11.538462
    6      89.0      12.860310
    2      85.0      13.793103

## Analysis and Findings

The histogram shows an approximately normal distribution of four-seam
fastball velocities, with most pitches falling between 92 and 98 MPH and
a peak around 95 MPH. The heatmap reveals that higher velocities
generally correspond with higher strikeout percentages, particularly
between 98 and 100 MPH. The highest strikeout percentage of 26.8%
occurred at 99 MPH in a 1–2 count, while the lowest was 9.5% at 89 MPH
in the same count. However, strikeout effectiveness varies across
different counts, and the correlation of 0.046 indicates a very weak
positive relationship overall. Although higher velocity may provide an
advantage, it is not a strong predictor of strikeout success on its own.
These findings highlight the importance of considering additional pitch
characteristics, such as movement, location, and release mechanics, when
evaluating pitching effectiveness.

## Question 2: Are Pitchers Using Their Most Effective Pitches in Two-Strike Counts?

Pitch selection plays an important role in a pitcher’s approach to
securing a strikeout. Comparing pitch usage with strikeout percentages
helps identify whether pitchers frequently rely on their most effective
pitches.

``` python
import squarify

strikeout_pct = pitches.groupby("pitch_type")["k"].mean() * 100

pitch_count = pitches.groupby("pitch_type")["k"].count()

pitch_summary = pd.DataFrame({
    "strikeout_pct": strikeout_pct,
    "pitch_count": pitch_count
})

pitch_summary = pitch_summary.reset_index()

pitch_summary = pitch_summary[pitch_summary["pitch_count"] >= 100]

pitch_summary = pitch_summary.sort_values("strikeout_pct", ascending=False)

print(pitch_summary)


plt.figure(figsize=(10, 6))

sns.barplot(
    data=pitch_summary,
    x="strikeout_pct",
    y="pitch_type",
    color="steelblue"
)

plt.title("Strikeout Effectiveness by Pitch Type")
plt.xlabel("Strikeout Percentage (%)")
plt.ylabel("Pitch Type")
plt.show()

two_strikes = df[df["strikes"] == 2]

pitch_usage = two_strikes["pitch_type"].value_counts(normalize=True) * 100

strikeout_pct = two_strikes.groupby("pitch_type")["k"].mean() * 100

plt.figure(figsize=(10, 6))

plt.scatter(pitch_usage, strikeout_pct.reindex(pitch_usage.index))

for pitch in pitch_usage.index:
    plt.text(pitch_usage[pitch], strikeout_pct[pitch], pitch)

plt.title("Pitch Usage vs. Strikeout Effectiveness")
plt.xlabel("Pitch Usage (%)")
plt.ylabel("Strikeout Percentage (%)")
plt.show()
```

       pitch_type  strikeout_pct  pitch_count
    16         SV      22.274882          633
    9          KC      21.717897         3481
    14         SL      21.088458        29822
    8          FS      21.005875         6979
    10         KN      20.967742          248
    2          CU      20.227873        12112
    15         ST      20.148184        12552
    5          FC      18.592188         9703
    6          FF      18.286967        52912
    0          CH      18.060326        18632
    13         SI      17.487633        19002

![](readme_files/figure-commonmark/cell-5-output-2.png)

![](readme_files/figure-commonmark/cell-5-output-3.png)

## Analysis and Findings

The bar chart shows that slurves, knuckle curves, and sliders had the
highest strikeout percentages, ranging from 21% to 22%. However, the
scatterplot shows that four-seam fastballs were the most frequently
thrown pitch despite having a lower strikeout percentage of
approximately 18%. Sliders were both frequently used and effective at
generating strikeouts. These findings suggest that pitchers do not
always rely on their most effective pitches and may benefit from
adjusting their pitch selection in two-strike counts.

## Question 3: How Does Arm Angle Influence Strikeout Effectiveness Across Different Pitch Types?

This analysis explores the relationship between arm angle and strikeout
effectiveness across the five most frequently thrown pitch types.

``` python
arm_data = pitches.dropna(subset=["arm_angle"]).copy()

arm_data["angle"] = (arm_data["arm_angle"] / 10).round() * 10

top_pitches = arm_data["pitch_type"].value_counts().head(5).index

arm_data = arm_data[arm_data["pitch_type"].isin(top_pitches)]

arm_summary = arm_data.groupby(["pitch_type", "angle"])["k"].agg(["mean", "count"]).reset_index()

arm_summary = arm_summary[arm_summary["count"] >= 100]

arm_summary["strikeout_pct"] = arm_summary["mean"] * 100

plt.figure(figsize=(10, 6))

sns.lineplot(data=arm_summary, x="angle", y="strikeout_pct",
             hue="pitch_type", marker="o")

plt.title("Strikeout Percentage by Arm Angle and Pitch Type")
plt.xlabel("Arm Angle (Degrees)")
plt.ylabel("Strikeout Percentage (%)")
plt.legend(title="Pitch Type")
plt.show()
```

![](readme_files/figure-commonmark/cell-6-output-1.png)

## Analysis and Findings

The graph shows that strikeout effectiveness varies by both arm angle
and pitch type. Sliders (SL) generally produced the highest strikeout
percentages, reaching approximately 23% at a 0-degree arm angle.
Changeups (CH) showed noticeable improvement as arm angle increased from
10 to 60 degrees, with strikeout percentages rising from approximately
13% to 21%. Four-seam fastballs (FF), however, were most effective at a
0-degree arm angle. These findings suggest that there is no universally
optimal arm angle. Instead, pitchers may benefit from identifying
release mechanics that complement their specific pitch types.

## Question 4: Can Pitch Characteristics Predict a Strikeout?

A logistic regression model is used to evaluate whether velocity, spin
rate, arm angle, pitch movement, and ball count can collectively predict
strikeout outcomes.

``` python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

features = ["release_speed", "release_spin_rate", "arm_angle",
            "pfx_x", "pfx_z", "balls"]

model_data = pitches.dropna(subset=features + ["k"])

X = model_data[features]
y = model_data["k"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))

print("Baseline Accuracy:", y_test.value_counts(normalize=True).max())

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
```

    Model Accuracy: 0.8088624338624338
    Baseline Accuracy: 0.8088624338624338
    Confusion Matrix:
    [[40359     0]
     [ 9537     0]]

## Analysis and Findings

The logistic regression model achieved an accuracy of 80.89%, which was
identical to the baseline accuracy. Although this initially appears to
be a strong result, the confusion matrix reveals that the model
predicted every pitch as a non-strikeout, failing to correctly identify
any of the 9,537 actual strikeouts. This demonstrates how accuracy can
be misleading when the dataset is imbalanced. The model, as currently
configured, is ineffective at predicting strikeouts. Future improvements
could include addressing class imbalance, adjusting the classification
threshold, and incorporating additional variables such as pitch
location, batter tendencies, and pitch sequencing.

## Conclusion

This project shows that strikeout effectiveness depends on more than
just velocity. Although faster pitches generally had higher strikeout
percentages, the overall relationship was weak. Pitch selection and arm
angle also played important roles, with effectiveness varying across
different pitch types. The logistic regression model struggled to
predict strikeouts, suggesting that additional factors, such as pitch
location and batter tendencies, should be considered. Ultimately,
pitchers may benefit more from developing a well-rounded pitch arsenal
and optimizing their individual strengths than from prioritizing
velocity alone.
