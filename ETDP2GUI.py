import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import ttkbootstrap as tb
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from numpy import dot
from numpy.linalg import norm
import operator

# Initialize main window
root = tb.Window(themename="superhero")
root.title("Telangana Tourism Recommendation System")
root.geometry("1000x700")

# Global Variables
data_db = None
vector = None
X = []
Y = []
data_file = None  # Allow dynamic dataset selection

# Function to upload dataset
def upload_dataset():
    global data_file
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
    if file_path:
        data_file = file_path
        text_output.insert(tk.END, f"Dataset selected: {data_file}\n")

# Function to process dataset
def process_dataset():
    global data_db
    text_output.delete('1.0', tk.END)
    
    if not data_file or not os.path.exists(data_file):
        text_output.insert(tk.END, "Error: Dataset file not found.\n")
        return
    
    try:
        data_db = pd.read_csv(data_file, encoding='utf-8')
        data_db.fillna("N/A", inplace=True)
        text_output.insert(tk.END, "Dataset loaded successfully!\n")
    except Exception as e:
        text_output.insert(tk.END, f"Failed to load dataset: {str(e)}\n")

# Function to train the model
def train_model():
    global X, Y, vector
    
    if data_db is None:
        text_output.insert(tk.END, "Error: No dataset loaded.\n")
        return
    
    X.clear()
    Y.clear()
    
    for i in range(len(data_db)):
        details = " ".join([str(data_db.iloc[i, j]).strip().lower() for j in range(1, len(data_db.columns))])
        X.append(details)
        Y.append(data_db.iloc[i, 0])  # Assuming 'Place Name' is the first column
    
    vector = TfidfVectorizer()
    X = vector.fit_transform(X).toarray()
    text_output.insert(tk.END, "Model trained successfully!\n")

# Function to predict recommendations
def predict():
    if vector is None or len(X) == 0:
        text_output.insert(tk.END, "Error: Train the model first.\n")
        return
    
    text_output.delete("1.0", tk.END)
    user_input = entry_pref.get().strip()
    
    if not user_input:
        text_output.insert(tk.END, "Error: Enter your preferences (Age, Gender, Travel Purpose, Budget, Duration).\n")
        return
    
    test_array = vector.transform([user_input.lower()]).toarray()[0]
    recommendations = []
    
    for i in range(len(X)):
        score = dot(X[i], test_array) / (norm(X[i]) * norm(test_array))
        if score > 0:
            recommendations.append((Y[i], score, i))
    
    recommendations.sort(key=operator.itemgetter(1), reverse=True)
    
    if recommendations:
        text_output.insert(tk.END, "Top Recommendations:\n\n")
        for place, _, idx in recommendations[:3]:  # Show top 3 matches
            details = data_db.iloc[idx]
            text_output.insert(tk.END, f"Place Name: {details[0]}\n")
            text_output.insert(tk.END, f"Travel Purpose: {details[3]}\n")
            text_output.insert(tk.END, f"Budget Range: {details[4]}\n")
            text_output.insert(tk.END, f"Preferred Activities: {details[5]}\n")
            text_output.insert(tk.END, f"Travel Companions: {details[6]}\n")
            text_output.insert(tk.END, f"Travel Style: {details[7]}\n")
            text_output.insert(tk.END, f"Duration: {details[8]} days\n")
            text_output.insert(tk.END, f"Rating: {details[9]}/5\n")
            text_output.insert(tk.END, f"Nearby Places: {details[10]}\n")
            text_output.insert(tk.END, f"Distance: {details[11]} km\n")
            text_output.insert(tk.END, f"Best Time to Visit: {details[12]}\n")
            text_output.insert(tk.END, f"Crowd Levels: {details[13]}\n")
            text_output.insert(tk.END, f"Activity Recommendations: {details[14]}\n")
            text_output.insert(tk.END, f"Description: {details[15]}\n")
            text_output.insert(tk.END, "\n------------------------------------\n")
    else:
        text_output.insert(tk.END, "No suitable recommendation found.\n")

# UI Layout
frame_top = ttk.Frame(root, padding=10)
frame_top.pack(fill="x")
label_title = ttk.Label(frame_top, text="Enhanced Tourism Data Platform", font=("Arial", 18, "bold"))
label_title.pack()

frame_buttons = ttk.Frame(root, padding=10)
frame_buttons.pack(fill="x")
btn_upload = ttk.Button(frame_buttons, text="Upload Dataset", command=upload_dataset, bootstyle="primary")
btn_upload.pack(side="left", padx=5)
btn_process = ttk.Button(frame_buttons, text="Process Data", command=process_dataset, bootstyle="success")
btn_process.pack(side="left", padx=5)
btn_train = ttk.Button(frame_buttons, text="Train Model", command=train_model, bootstyle="info")
btn_train.pack(side="left", padx=5)

frame_input = ttk.Frame(root, padding=10)
frame_input.pack(fill="x")
label_pref = ttk.Label(frame_input, text="Enter Preferences (Age, Gender, Purpose, Budget, Duration):")
label_pref.pack(side="left", padx=5)
entry_pref = ttk.Entry(frame_input, width=50)
entry_pref.pack(side="left", padx=5)
btn_predict = ttk.Button(frame_input, text="Get Recommendation", command=predict, bootstyle="warning")
btn_predict.pack(side="left", padx=5)

frame_output = ttk.Frame(root, padding=10)
frame_output.pack(fill="both", expand=True)
text_output = tk.Text(frame_output, height=20, width=100)
text_output.pack()

# Run Tkinter loop
root.mainloop()
