import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from PIL import Image, ImageTk
from catboost import CatBoostRegressor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =====================================================
# 1. 路径设置
# =====================================================
model_dir = r"D:\ML-Research\模型预测结果\CATBoost最佳模型"

model_path = os.path.join(model_dir, "CatBoost_FRP_UHPC_best_model.cbm")
scaler_path = os.path.join(model_dir, "CatBoost_scaler.pkl")
feature_info_path = os.path.join(model_dir, "CatBoost_feature_info.pkl")

logo_path = r"E:\桌面\南林校徽.png"

output_temp_dir = os.path.join(model_dir, "GUI_Output")
os.makedirs(output_temp_dir, exist_ok=True)


# =====================================================
# 2. 模型性能
# =====================================================
MODEL_R2 = 0.8378
MODEL_RMSE = 4.2647
MODEL_MAE = 2.7921
DATABASE_SIZE = 890


# =====================================================
# 3. 加载模型
# =====================================================
if not os.path.exists(model_path):
    raise FileNotFoundError(f"找不到模型文件：{model_path}")

model = CatBoostRegressor()
model.load_model(model_path)

scaler = joblib.load(scaler_path)
feature_info = joblib.load(feature_info_path)

numeric_cols = feature_info["numeric_cols"]
categorical_cols = feature_info["categorical_cols"]
feature_order = feature_info["feature_order"]


# =====================================================
# 4. 全局变量
# =====================================================
last_input_df = None
last_processed_df = None
last_prediction = None
last_shap_values = None
last_shap_percent = None
last_contribution_fig = None


# =====================================================
# 5. 预处理函数
# =====================================================
def preprocess_input(df):
    df_processed = pd.DataFrame()

    if len(numeric_cols) > 0:
        X_num = pd.DataFrame(
            scaler.transform(df[numeric_cols]),
            columns=numeric_cols
        )
        df_processed = pd.concat([df_processed, X_num], axis=1)

    if len(categorical_cols) > 0:
        X_cat = df[categorical_cols].astype(str).fillna("Missing")
        df_processed = pd.concat([df_processed, X_cat], axis=1)

    df_processed = df_processed[feature_order]

    return df_processed


# =====================================================
# 6. 单个预测
# =====================================================
def single_predict():
    global last_input_df, last_processed_df, last_prediction

    try:
        input_df = pd.DataFrame({
            "fc": [float(entry_fc.get())],
            "d": [float(entry_d.get())],
            "c/d": [float(entry_cd.get())],
            "l/d": [float(entry_ld.get())],
            "Bar surface treatment": [combo_surface.get()]
        })

        X_input = preprocess_input(input_df)
        pred = model.predict(X_input)[0]

        last_input_df = input_df
        last_processed_df = X_input
        last_prediction = pred

        result_var.set(f"Predicted bond strength τu = {pred:.3f} MPa")

    except Exception as e:
        messagebox.showerror("Error", f"Prediction failed.\n\n{e}")


# =====================================================
# 7. SHAP解释
# =====================================================
def shap_explain():
    global last_shap_values, last_shap_percent, last_contribution_fig

    try:
        if last_processed_df is None:
            messagebox.showwarning("Warning", "Please run single prediction first.")
            return

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(last_processed_df)

        shap_values = np.array(shap_values).reshape(-1)

        abs_sum = np.sum(np.abs(shap_values))
        shap_percent = np.abs(shap_values) / abs_sum * 100

        last_shap_values = shap_values
        last_shap_percent = shap_percent

        shap_text.delete("1.0", tk.END)
        shap_text.insert(tk.END, "Feature contribution based on SHAP values\n")
        shap_text.insert(tk.END, "-" * 48 + "\n")

        for feature, value, percent in zip(feature_order, shap_values, shap_percent):
            shap_text.insert(
                tk.END,
                f"{feature:<25s} SHAP = {value:>8.4f}    Contribution = {percent:>6.2f}%\n"
            )

        # 单样本贡献率图
        plt.figure(figsize=(7, 5))
        plt.barh(feature_order, shap_percent)
        plt.xlabel("Contribution ratio / %", fontsize=13)
        plt.ylabel("Input features", fontsize=13)
        plt.title("Single-sample feature contribution", fontsize=15)
        plt.tight_layout()

        fig_path = os.path.join(output_temp_dir, "Single_Sample_SHAP_Contribution.png")
        plt.savefig(fig_path, dpi=600)
        plt.close()

        last_contribution_fig = fig_path

        messagebox.showinfo("Done", "SHAP explanation and contribution figure generated.")

    except Exception as e:
        messagebox.showerror("Error", f"SHAP explanation failed.\n\n{e}")


# =====================================================
# 8. Excel批量预测
# =====================================================
def batch_predict():
    try:
        file_path = filedialog.askopenfilename(
            title="Select Excel file",
            filetypes=[("Excel files", "*.xlsx *.xls")]
        )

        if not file_path:
            return

        df = pd.read_excel(file_path)

        required_cols = numeric_cols + categorical_cols

        for col in required_cols:
            if col not in df.columns:
                messagebox.showerror("Error", f"Missing required column: {col}")
                return

        X_input = preprocess_input(df)
        df["Predicted τu / MPa"] = model.predict(X_input)

        save_path = filedialog.asksaveasfilename(
            title="Save prediction results",
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")]
        )

        if save_path:
            df.to_excel(save_path, index=False)
            messagebox.showinfo("Done", f"Batch prediction completed.\n\nSaved to:\n{save_path}")

    except Exception as e:
        messagebox.showerror("Error", f"Batch prediction failed.\n\n{e}")


# =====================================================
# 9. 导出单样本Excel
# =====================================================
def export_excel():
    try:
        if last_input_df is None or last_prediction is None:
            messagebox.showwarning("Warning", "Please run single prediction first.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Export Excel report",
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")]
        )

        if not save_path:
            return

        df_export = last_input_df.copy()
        df_export["Predicted τu / MPa"] = last_prediction

        if last_shap_values is not None:
            for feature, shap_value, percent in zip(feature_order, last_shap_values, last_shap_percent):
                df_export[f"SHAP_{feature}"] = shap_value
                df_export[f"Contribution_{feature}_%"] = percent

        df_export.to_excel(save_path, index=False)

        messagebox.showinfo("Done", f"Excel report exported:\n{save_path}")

    except Exception as e:
        messagebox.showerror("Error", f"Excel export failed.\n\n{e}")


# =====================================================
# 10. 导出PDF报告
# =====================================================
def export_pdf():
    try:
        if last_input_df is None or last_prediction is None:
            messagebox.showwarning("Warning", "Please run single prediction first.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Export PDF report",
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")]
        )

        if not save_path:
            return

        c = canvas.Canvas(save_path, pagesize=A4)
        width, height = A4

        c.setFont("Times-Bold", 16)
        c.drawString(60, height - 60, "FRP-UHPC Bond Strength Prediction Report")

        c.setFont("Times-Roman", 11)
        c.drawString(60, height - 90, "Model: CatBoost")
        c.drawString(60, height - 110, f"Database size: {DATABASE_SIZE} samples")
        c.drawString(60, height - 130, f"Test R2: {MODEL_R2:.4f}")
        c.drawString(60, height - 150, f"Test RMSE: {MODEL_RMSE:.4f} MPa")
        c.drawString(60, height - 170, f"Test MAE: {MODEL_MAE:.4f} MPa")

        c.setFont("Times-Bold", 13)
        c.drawString(60, height - 210, "Input parameters")

        c.setFont("Times-Roman", 11)
        y_pos = height - 235
        for col in last_input_df.columns:
            c.drawString(80, y_pos, f"{col}: {last_input_df[col].iloc[0]}")
            y_pos -= 20

        c.setFont("Times-Bold", 13)
        c.drawString(60, y_pos - 10, "Prediction result")

        c.setFont("Times-Roman", 12)
        c.drawString(80, y_pos - 35, f"Predicted bond strength tau_u = {last_prediction:.4f} MPa")

        y_pos -= 75

        if last_shap_values is not None:
            c.setFont("Times-Bold", 13)
            c.drawString(60, y_pos, "SHAP-based feature contribution")
            y_pos -= 25

            c.setFont("Times-Roman", 10)
            for feature, shap_value, percent in zip(feature_order, last_shap_values, last_shap_percent):
                c.drawString(
                    80,
                    y_pos,
                    f"{feature}: SHAP = {shap_value:.4f}, Contribution = {percent:.2f}%"
                )
                y_pos -= 18

            if last_contribution_fig is not None and os.path.exists(last_contribution_fig):
                c.drawImage(last_contribution_fig, 80, 110, width=430, height=300)

        c.setFont("Times-Roman", 10)
        c.drawString(60, 60, "Developed by: Xinyu Hu")
        c.drawString(60, 45, "Nanjing Forestry University")

        c.save()

        messagebox.showinfo("Done", f"PDF report exported:\n{save_path}")

    except Exception as e:
        messagebox.showerror("Error", f"PDF export failed.\n\n{e}")


# =====================================================
# 11. GUI界面
# =====================================================
root = tk.Tk()
root.title("CatBoost FRP-UHPC Bond Strength Prediction System")
root.geometry("980x760")
root.resizable(False, False)

# Logo
if os.path.exists(logo_path):
    try:
        img = Image.open(logo_path)
        img = img.resize((80, 80))
        logo_img = ImageTk.PhotoImage(img)
        logo_label = tk.Label(root, image=logo_img)
        logo_label.place(x=30, y=20)
    except:
        pass

title_label = tk.Label(
    root,
    text="FRP-UHPC Bond Strength Prediction System",
    font=("Times New Roman", 20, "bold")
)
title_label.pack(pady=18)

subtitle_label = tk.Label(
    root,
    text="CatBoost-based intelligent prediction and SHAP interpretation platform",
    font=("Times New Roman", 13)
)
subtitle_label.pack()

model_info = tk.Label(
    root,
    text=f"Database: {DATABASE_SIZE} samples    Model: CatBoost    Test R² = {MODEL_R2:.4f}    Test RMSE = {MODEL_RMSE:.4f}",
    font=("Times New Roman", 12, "bold"),
    fg="darkgreen"
)
model_info.pack(pady=10)


main_frame = tk.Frame(root)
main_frame.pack(pady=10)


# 左侧输入区
input_frame = tk.LabelFrame(
    main_frame,
    text="Input parameters",
    font=("Times New Roman", 12, "bold"),
    padx=15,
    pady=15
)
input_frame.grid(row=0, column=0, padx=20, pady=10, sticky="n")


label_font = ("Times New Roman", 12)
entry_font = ("Times New Roman", 12)

tk.Label(input_frame, text="UHPC compressive strength, fc / MPa", font=label_font).grid(row=0, column=0, sticky="w", pady=8)
entry_fc = tk.Entry(input_frame, font=entry_font, width=18)
entry_fc.grid(row=0, column=1, pady=8)

tk.Label(input_frame, text="FRP bar diameter, d / mm", font=label_font).grid(row=1, column=0, sticky="w", pady=8)
entry_d = tk.Entry(input_frame, font=entry_font, width=18)
entry_d.grid(row=1, column=1, pady=8)

tk.Label(input_frame, text="Concrete cover ratio, c/d", font=label_font).grid(row=2, column=0, sticky="w", pady=8)
entry_cd = tk.Entry(input_frame, font=entry_font, width=18)
entry_cd.grid(row=2, column=1, pady=8)

tk.Label(input_frame, text="Embedment length ratio, l/d", font=label_font).grid(row=3, column=0, sticky="w", pady=8)
entry_ld = tk.Entry(input_frame, font=entry_font, width=18)
entry_ld.grid(row=3, column=1, pady=8)

tk.Label(input_frame, text="Bar surface treatment", font=label_font).grid(row=4, column=0, sticky="w", pady=8)
combo_surface = ttk.Combobox(
    input_frame,
    values=["Sand coated", "Deformed", "Smooth"],
    font=entry_font,
    width=16,
    state="readonly"
)
combo_surface.grid(row=4, column=1, pady=8)
combo_surface.current(0)


range_label = tk.Label(
    input_frame,
    text="Recommended range:\nfc: 110–195 MPa\n d: 10–20 mm\nc/d: 1–7\nl/d: 1–10",
    font=("Times New Roman", 10),
    justify="left",
    fg="gray25"
)
range_label.grid(row=5, column=0, columnspan=2, pady=15, sticky="w")


# 右侧SHAP区
shap_frame = tk.LabelFrame(
    main_frame,
    text="SHAP interpretation",
    font=("Times New Roman", 12, "bold"),
    padx=10,
    pady=10
)
shap_frame.grid(row=0, column=1, padx=20, pady=10, sticky="n")

shap_text = tk.Text(
    shap_frame,
    width=55,
    height=18,
    font=("Consolas", 10)
)
shap_text.pack()


# 结果
result_var = tk.StringVar()
result_var.set("The prediction results will be displayed here.")

result_label = tk.Label(
    root,
    textvariable=result_var,
    font=("Times New Roman", 17, "bold"),
    fg="blue"
)
result_label.pack(pady=12)


# 按钮区
button_frame = tk.Frame(root)
button_frame.pack(pady=8)

tk.Button(button_frame, text="Single prediction", width=18, font=("Times New Roman", 11, "bold"), command=single_predict).grid(row=0, column=0, padx=8, pady=6)
tk.Button(button_frame, text="SHAP explanation", width=18, font=("Times New Roman", 11, "bold"), command=shap_explain).grid(row=0, column=1, padx=8, pady=6)
tk.Button(button_frame, text="Batch prediction", width=18, font=("Times New Roman", 11, "bold"), command=batch_predict).grid(row=0, column=2, padx=8, pady=6)
tk.Button(button_frame, text="Export Excel", width=18, font=("Times New Roman", 11, "bold"), command=export_excel).grid(row=1, column=0, padx=8, pady=6)
tk.Button(button_frame, text="Export PDF report", width=18, font=("Times New Roman", 11, "bold"), command=export_pdf).grid(row=1, column=1, padx=8, pady=6)


# 作者信息
author_label = tk.Label(
    root,
    text="Developed by: Xinyu Hu\nNanjing Forestry University",
    font=("Times New Roman", 11),
    fg="gray20"
)
author_label.pack(pady=12)

root.mainloop()