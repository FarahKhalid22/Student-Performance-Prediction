"""Execute from the project directory. All figures and scores are regenerated."""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
import matplotlib.pyplot as plt
import json
# Input audit
raw = pd.read_csv("StudentPerformanceFactors.csv")
print(raw.shape, raw.duplicated().sum())
print(raw.isna().sum().loc[lambda s: s > 0])
data = raw.drop_duplicates().query("0 <= Exam_Score <= 100")
X = data.drop(columns="Exam_Score")
y = data.Exam_Score
A, B, a, b = train_test_split(X, y, test_size=.2, random_state=42)
num = A.select_dtypes("number").columns.tolist()
cat = A.select_dtypes("object").columns.tolist()
# First iteration
def score(pred):
    return [root_mean_squared_error(b, pred),
            mean_absolute_error(b, pred), r2_score(b, pred)]
initial = LinearRegression().fit(A[num], a)
base = initial.predict(B[num])
print("Numeric OLS", score(base))
# Transformation
categories = make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore",
                                         sparse_output=False, drop="first"))
prep = ColumnTransformer([("z", StandardScaler(), num),
                          ("group", categories, cat)])
# Model selection
folds = KFold(5, shuffle=True, random_state=42)
forest = RandomForestRegressor(n_estimators=100, random_state=42)
plans = {"Full OLS": (LinearRegression(), {}),
         "Ridge": (Ridge(), {"ridge__alpha": [.1, 1, 10, 100]}),
         "Forest": (forest, {"randomforestregressor__min_samples_leaf":
                             [1, 5, 15]})}
runs, cv = {}, {}
for name, (reg, grid) in plans.items():
    search = GridSearchCV(make_pipeline(prep, reg), grid, cv=folds,
                          scoring="neg_root_mean_squared_error", n_jobs=3)
    search.fit(A, a)
    runs[name] = search.best_estimator_
    cv[name] = -search.best_score_
    print(name, search.best_params_, cv[name],
          -search.cv_results_["mean_test_score"])
winner = min(cv, key=cv.get)
# Evaluation
preds = {"Mean": DummyRegressor().fit(A, a).predict(B),
         "Numeric OLS": base}
preds.update({k: m.predict(B) for k, m in runs.items()})
results = pd.DataFrame({k: score(v) for k, v in preds.items()},
                       index=["RMSE", "MAE", "R2"]).T
results.to_csv("metrics.csv")
print(results)
p = preds[winner]
for mask in [b > 75, b <= 75]:
    print(mask.sum(), abs(b[mask]-p[mask]).mean(), (p[mask]-b[mask]).mean())
train = A.assign(Exam_Score=a)
# Associations
fields = num + ["Exam_Score"]
matrix = train[fields].corr()
for col in num:
    r, prob = pearsonr(A[col], a)
    print(col, r, prob)
model = runs[winner]
transform = model[0]
print(train.shape,a.describe(),transform.transform(A).shape)
print(A[cat].isna().sum().sum(),A.isna().any(axis=1).sum())
print(train.groupby("Access_to_Resources").Exam_Score.agg(["median","mean","size"]))
print(np.polyfit(A.Attendance,a,1))
# Export additive predictor as a reference profile and one-field shifts.
assert winner in ["Full OLS","Ridge"]
ref = A.mode().iloc[[0]].copy()
ref[num] = A[num].median().values
center = float(model.predict(ref)[0])
effects = {}
for col in X:
    values = sorted(A[col].dropna().unique().tolist())
    if col in num:
        values = list(range(min(values),max(values)+1))
    frame = pd.concat([ref]*len(values),ignore_index=True)
    frame[col] = values
    effects[col] = dict(zip(map(str,values), model.predict(frame)-center))
defaults = {k:str(int(ref[k].iloc[0])) if k in num else ref[k].iloc[0] for k in X}
for i, row in B.fillna(A.mode().iloc[0]).iterrows():
    val = center + sum(effects[k][str(row[k])] for k in X)
    assert abs(val-p[B.index.get_loc(i)]) < 1e-6
print(center,defaults)
obj = dict(effects=effects,defaults=defaults,center=center,name=winner,
           results=results.round(4).to_dict("index"))
from pathlib import Path
if Path("template.html").exists():
    Path("ExamPredictor.html").write_text(Path("template.html").read_text().replace("DATASET",json.dumps(obj)))
Path("model.json").write_text(json.dumps(obj))
# Research figures
navy, teal, orange = "#153b56","#09827d","#c55023"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"text.color":navy})
def save(name):
    plt.tight_layout()
    plt.savefig(name+".png",dpi=185,bbox_inches="tight")
    plt.close()
fig, ax = plt.subplots(figsize=(8,4.4))
names = ["Study","Attendance","Sleep","Prior","Tutoring","Activity","Exam"]
ax.imshow(matrix,cmap="RdBu",vmin=-1,vmax=1,aspect="auto")
ax.set_xticks(range(7),names)
ax.set_yticks(range(7),names)
for i in range(7):
    for j in range(7):
        x = matrix.iloc[i,j]
        ax.text(j,i,f"{x:.2f}",ha="center",va="center",
                color="white" if abs(x)>.5 else navy)
save("corr")
fig, ax = plt.subplots(figsize=(8,3.1))
ax.scatter(A.Attendance,a,alpha=.09,s=14,color=teal)
xx = np.array([60,100])
ax.plot(xx,np.polyval(np.polyfit(A.Attendance,a,1),xx),color=orange,lw=3)
ax.set(xlabel="Attendance (%)",ylabel="Exam score")
save("line")
fig, ax = plt.subplots(figsize=(8,3))
levels = ["Low","Medium","High"]
ax.boxplot([a[A.Access_to_Resources == k] for k in levels],
           tick_labels=levels,vert=False,patch_artist=True,
           boxprops=dict(facecolor="#9edbd4"),medianprops=dict(color=navy,lw=2),
           flierprops=dict(markersize=3,markeredgecolor=teal))
ax.set(xlabel="Exam score",ylabel="Resource access")
save("box")
fig, axes = plt.subplots(1,2,figsize=(9,3.1))
for ax,metric in zip(axes,["RMSE","MAE"]):
    vals = results[metric]
    bars = ax.barh(results.index,vals,color=[navy]*3+[teal,navy])
    ax.bar_label(bars,fmt="%.3f",padding=4)
    ax.set(xlim=(0,vals.max()*1.32),xlabel=metric+" (points)")
save("errors")
fig, ax = plt.subplots(figsize=(8,3))
ax.scatter(b,p,s=14,alpha=.45,c=np.where(b>75,orange,teal))
ax.plot([54,100],[54,100],"--",color=navy)
ax.set(xlabel="Observed score",ylabel="Ridge prediction")
save("fit")
