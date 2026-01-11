# Placement Prediction using Machine Learning

## Problem Statement
Predict whether a student will be placed based on academic performance, skills,
internships, and training using machine learning.

## Dataset
The dataset contains student academic and skill-related features such as CGPA,
internships, projects, aptitude scores, soft skills, and placement status.

## Exploratory Data Analysis (EDA)
- Analyzed placement distribution (Placed vs Not Placed)
- Observed that students with higher CGPA have a higher chance of placement
- Found that internship experience significantly improves placement probability

## Data Preprocessing
- Removed non-informative column (StudentID)
- Encoded categorical variables (Yes/No → 1/0)
- Converted placement status to binary values

## Model Used
- Logistic Regression

## Model Evaluation
- Achieved an accuracy of **79.45%** on the test dataset

## Conclusion
Academic performance and practical experience such as internships play a major
role in student placements. The model performs well as a baseline classifier.
