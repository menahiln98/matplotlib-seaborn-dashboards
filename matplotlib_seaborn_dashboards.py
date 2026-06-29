import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# ── Dataset ──────────────────────────────────────────────
data = {
    "Name":       ["Amna", "Bahram", "Cahil", "Danish", "Elnaz",
                   "Farhad", "Ghazaleh", "Haider", "Iram", "Jahan",
                   "Kaveh", "Layl", "Mahnaz", "Nava", "Omed",
                   "Peyman", "Qirat", "Rudaba", "Sameer", "Tabana"],
    "Department": ["HR", "IT", "Finance", "IT", "HR",
                   "Finance", "IT", "HR", "Finance", "IT",
                   "HR", "IT", "Finance", "IT", "HR",
                   "Finance", "IT", "HR", "Finance", "IT"],
    "City":       ["Lahore", "Karachi", "Lahore", "Islamabad", "Karachi",
                   "Lahore", "Islamabad", "Karachi", "Lahore", "Islamabad",
                   "Karachi", "Lahore", "Islamabad", "Karachi", "Lahore",
                   "Islamabad", "Karachi", "Lahore", "Islamabad", "Karachi"],
    "Salary":     [50000, 80000, 65000, 90000, 72000,
                   60000, 95000, 48000, 70000, 85000,
                   55000, 92000, 67000, 88000, 52000,
                   63000, 91000, 49000, 74000, 86000],
    "Experience": [3, 8, 5, 12, 4, 6, 10, 2, 7, 9,
                   4, 11, 6, 9, 3, 5, 10, 2, 8, 9],
    "Score":      [85, 90, 78, 95, 88, 70, 92, 65, 80, 91,
                   83, 94, 76, 89, 72, 68, 93, 60, 82, 87],
    "Age":        [28, 35, 32, 45, 29, 38, 42, 26, 36, 40,
                   30, 44, 34, 41, 27, 33, 43, 25, 37, 39]
}
df = pd.DataFrame(data)

# Feature engineering
conditions = [df["Score"] >= 90, df["Score"] >= 80, df["Score"] >= 70]
choices    = ["A", "B", "C"]
df["Grade"] = np.select(conditions, choices, default="D")
df["Bonus"]      = np.where(df["Department"] == "IT",
                             df["Salary"] * 0.15,
                             df["Salary"] * 0.10)
df["Total_Comp"] = df["Salary"] + df["Bonus"]


# ── DASHBOARD 1: Overview (2x2) ───────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Company Overview Dashboard",
             fontsize=20, fontweight="bold", y=1.01)

# 1. Avg salary by department
dept_salary = df.groupby("Department")["Salary"].mean().reset_index()
axes[0, 0].bar(dept_salary["Department"],
               dept_salary["Salary"],
               color=["#3498db", "#e74c3c", "#2ecc71"],
               edgecolor="black")
for i, v in enumerate(dept_salary["Salary"]):
    axes[0, 0].text(i, v + 500, f"{v:,.0f}",
                    ha="center", fontweight="bold")
axes[0, 0].set_title("Avg Salary by Department", fontweight="bold")
axes[0, 0].set_ylabel("Salary (PKR)")
axes[0, 0].grid(axis="y", alpha=0.3)

# 2. Employee count by department
dept_count = df["Department"].value_counts()
axes[0, 1].pie(dept_count.values,
               labels=dept_count.index,
               autopct="%1.1f%%",
               colors=["#3498db", "#e74c3c", "#2ecc71"],
               startangle=90,
               explode=[0.05] * len(dept_count))
axes[0, 1].set_title("Employee Distribution", fontweight="bold")

# 3. Salary distribution
axes[1, 0].hist(df["Salary"], bins=8,
                color="#9b59b6", edgecolor="black", alpha=0.8)
axes[1, 0].axvline(df["Salary"].mean(),
                   color="red", linewidth=2,
                   linestyle="--",
                   label=f'Mean: {df["Salary"].mean():,.0f}')
axes[1, 0].set_title("Salary Distribution", fontweight="bold")
axes[1, 0].set_xlabel("Salary")
axes[1, 0].set_ylabel("Count")
axes[1, 0].legend()
axes[1, 0].grid(axis="y", alpha=0.3)

# 4. Experience vs Salary scatter
colors_map = {"HR": "#3498db", "IT": "#e74c3c", "Finance": "#2ecc71"}
for dept in df["Department"].unique():
    subset = df[df["Department"] == dept]
    axes[1, 1].scatter(subset["Experience"],
                       subset["Salary"],
                       label=dept,
                       color=colors_map[dept],
                       s=100, alpha=0.8, edgecolor="black")
axes[1, 1].set_title("Experience vs Salary", fontweight="bold")
axes[1, 1].set_xlabel("Years of Experience")
axes[1, 1].set_ylabel("Salary")
axes[1, 1].legend(title="Department")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("dashboard_overview.png", dpi=150, bbox_inches="tight")
plt.show()
print("Dashboard 1 saved.")


# ── DASHBOARD 2: Performance (2x2) ───────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Performance Dashboard",
             fontsize=20, fontweight="bold", y=1.01)

# 1. Score distribution by department (boxplot)
sns.boxplot(data=df, x="Department", y="Score",
            palette="Set2", ax=axes[0, 0])
axes[0, 0].set_title("Score Distribution by Department",
                      fontweight="bold")
axes[0, 0].grid(axis="y", alpha=0.3)

# 2. Grade distribution (bar)
grade_count = df["Grade"].value_counts().sort_index()
colors_grade = {"A": "#2ecc71", "B": "#3498db",
                "C": "#f39c12", "D": "#e74c3c"}
bars = axes[0, 1].bar(grade_count.index,
                       grade_count.values,
                       color=[colors_grade[g] for g in grade_count.index],
                       edgecolor="black")
for bar in bars:
    axes[0, 1].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.1,
                    str(int(bar.get_height())),
                    ha="center", fontweight="bold")
axes[0, 1].set_title("Grade Distribution", fontweight="bold")
axes[0, 1].set_xlabel("Grade")
axes[0, 1].set_ylabel("Count")
axes[0, 1].grid(axis="y", alpha=0.3)

# 3. Top 10 performers (horizontal bar)
top10 = df.nlargest(10, "Score")[["Name", "Score"]].reset_index(drop=True)
colors_top = ["#2ecc71" if s >= 90 else "#3498db" if s >= 80
              else "#f39c12" for s in top10["Score"]]
axes[1, 0].barh(top10["Name"], top10["Score"],
                color=colors_top, edgecolor="black")
axes[1, 0].set_title("Top 10 Performers", fontweight="bold")
axes[1, 0].set_xlabel("Score")
axes[1, 0].axvline(90, color="red", linestyle="--",
                   linewidth=1, label="Grade A line")
axes[1, 0].legend()
axes[1, 0].grid(axis="x", alpha=0.3)

# 4. Score vs Salary scatter
scatter = axes[1, 1].scatter(df["Score"], df["Salary"],
                              c=df["Experience"],
                              cmap="viridis",
                              s=120, alpha=0.8,
                              edgecolor="black")
plt.colorbar(scatter, ax=axes[1, 1], label="Experience (years)")
axes[1, 1].set_title("Score vs Salary\n(color = experience)",
                      fontweight="bold")
axes[1, 1].set_xlabel("Performance Score")
axes[1, 1].set_ylabel("Salary")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("dashboard_performance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Dashboard 2 saved.")


# ── DASHBOARD 3: Correlation & City (1x2 + heatmap) ──────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Correlation & City Dashboard",
             fontsize=20, fontweight="bold")

# 1. Heatmap
corr = df[["Salary", "Experience", "Score", "Age"]].corr()
sns.heatmap(corr,
            annot=True, fmt=".2f",
            cmap="coolwarm",
            vmin=-1, vmax=1,
            square=True,
            linewidths=0.5,
            ax=axes[0])
axes[0].set_title("Correlation Heatmap", fontweight="bold")

# 2. Avg salary by city
city_salary = df.groupby("City")["Salary"].mean().reset_index()
sns.barplot(data=city_salary,
            x="City", y="Salary",
            palette="husl",
            ax=axes[1],
            errorbar=None)
axes[1].set_title("Avg Salary by City", fontweight="bold")
axes[1].set_ylabel("Average Salary")
axes[1].grid(axis="y", alpha=0.3)

# 3. Employee count by city and department
city_dept = df.groupby(["City", "Department"]).size().reset_index(name="Count")
sns.barplot(data=city_dept,
            x="City", y="Count",
            hue="Department",
            palette="Set2",
            ax=axes[2],
            errorbar=None)
axes[2].set_title("Headcount by City & Department", fontweight="bold")
axes[2].set_ylabel("Count")
axes[2].legend(title="Department")
axes[2].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("dashboard_correlation_city.png", dpi=150, bbox_inches="tight")
plt.show()
print("Dashboard 3 saved.")

print("\nAll 3 dashboards saved as PNG files.")