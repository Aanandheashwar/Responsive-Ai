import pandas as pd

data = {
    "Name": ["Ram", "Sita", "Raju"],
    "Marks": [90, 80, 85]
}

df = pd.DataFrame(data)
print("Full Data:")
print(df)

print("\nAverage Marks:")
print(df["Marks"].mean())

print("\nStudents with Marks > 85:")
print(df[df["Marks"] > 85])
