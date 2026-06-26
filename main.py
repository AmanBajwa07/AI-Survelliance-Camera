import tkinter as tk
from ui.UI_dashboard import Dashboard

if __name__ == "__main__":
    root = tk.Tk()

    # Use multiple cameras (0 = webcam, can add 1, 2...)
    sources = [0]   # change to [0,1] or [0,1,2]

    app = Dashboard(root, sources)
    root.mainloop()