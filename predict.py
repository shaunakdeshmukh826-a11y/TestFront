import joblib
from feature_extractor import extract_features


# Load trained model
model = joblib.load("codeaid_complexity_model.pkl")


# Python code to test
code = """
def process_students(students):
    results = []

    for student in students:
        name = student["name"]
        marks = student["marks"]

        total = sum(marks)
        average = total / len(marks)

        if average >= 75:
            grade = "A"

        elif average >= 60:
            grade = "B"

        elif average >= 50:
            grade = "C"

        else:
            grade = "D"

        if average >= 50:
            status = "Pass"
        else:
            status = "Fail"

        results.append({
            "name": name,
            "average": round(average, 2),
            "grade": grade,
            "status": status
        })

    return results


students = [
    {"name": "Amit", "marks": [78, 82, 75]},
    {"name": "Rahul", "marks": [65, 70, 62]},
    {"name": "Priya", "marks": [48, 55, 52]},
    {"name": "Neha", "marks": [90, 85, 88]}
]

result = process_students(students)

for student in result:
    print(student)
"""


# Extract the 16 features
features = extract_features(code)

print("\nExtracted Features:")
print(features)


# Predict complexity
prediction = model.predict(features)[0]

print("\n==============================")
print("Predicted Complexity:", prediction)
print("==============================")