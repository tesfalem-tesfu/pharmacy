# gui_app.py - Pharmacy Recommender with Tkinter GUI (NO ERRORS)
import tkinter as tk
from tkinter import ttk, messagebox

# Import your modules (this works when run from project root)
from src.data_loader import load_data
from src.similarity import compute_similarity
from src.recommender import predict_recommendations

# Load data at startup
try:
    matrix = load_data("data/pharmacy_data.csv")
    sim_df = compute_similarity(matrix)
except Exception as e:
    messagebox.showerror("Data Error", f"Cannot load data:\n{e}")
    exit()


def get_recommendations():
    try:
        selected = user_combo.get()
        user_id = int(selected.split()[1])  # "User 1" → 1

        recs = predict_recommendations(matrix, sim_df, user_id, k=3, top_n=5)

        result_text.delete(1.0, tk.END)
        result_text.insert(tk.END, f"TOP RECOMMENDATIONS FOR USER {user_id}\n", "title")
        result_text.insert(tk.END, "=" * 52 + "\n\n")

        for rank, (item, score) in enumerate(recs, 1):
            result_text.insert(tk.END, f"{rank}. {item}\n", "item")
            result_text.insert(
                tk.END, f"   Predicted rating: {score:.2f} ⭐\n\n", "score"
            )

    except Exception as e:
        messagebox.showerror("Error", f"Something went wrong:\n{e}")


# Create window
root = tk.Tk()
root.title("Pharmacy Recommender System")
root.geometry("720x620")
root.configure(bg="#f4f6f9")

# Title
title_label = tk.Label(
    root,
    text="PHARMACY RECOMMENDER",
    font=("Helvetica", 22, "bold"),
    bg="#f4f6f9",
    fg="#2c3e50",
)
title_label.pack(pady=25)

# User selection frame
select_frame = tk.Frame(root, bg="#f4f6f9")
select_frame.pack(pady=15)

tk.Label(select_frame, text="Select Customer:", font=("Arial", 14), bg="#f4f6f9").pack(
    side=tk.LEFT, padx=10
)
user_combo = ttk.Combobox(
    select_frame,
    values=[f"User {uid}" for uid in sorted(matrix.index)],
    state="readonly",
    font=("Arial", 12),
    width=12,
)
user_combo.set("User 1")
user_combo.pack(side=tk.LEFT, padx=10)

# Button
get_btn = tk.Button(
    root,
    text="Get Recommendations",
    font=("Arial", 14, "bold"),
    bg="#3498db",
    fg="white",
    activebackground="#2980b9",
    command=get_recommendations,
    height=2,
    width=25,
    relief="raised",
)
get_btn.pack(pady=25)

# Results box
result_text = tk.Text(
    root,
    height=18,
    width=80,
    font=("Consolas", 12),
    bg="white",
    relief="solid",
    borderwidth=2,
    padx=10,
    pady=10,
)
result_text.pack(padx=30, pady=10)

# Text styling
result_text.tag_configure(
    "title", font=("Helvetica", 16, "bold"), foreground="#2c3e50", justify="center"
)
result_text.tag_configure("item", font=("Arial", 13, "bold"), foreground="#2c3e50")
result_text.tag_configure("score", foreground="#e74c3c", font=("Arial", 11, "italic"))

# Footer
footer = tk.Label(
    root,
    text="Machine Learning Course Project © 2025",
    font=("Arial", 10),
    bg="#f4f6f9",
    fg="gray",
)
footer.pack(side=tk.BOTTOM, pady=15)

# Start GUI
root.mainloop()
