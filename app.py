import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr

# Load and clean dataset
df = pd.read_csv("NewResult.csv", sep=";")
df["user_id_clean"] = df["user_id"].astype(str).str.strip().str.lower()

# Define wellbeing category
def categorize(score):
    if score < 4.5:
        return "⚠️ At Risk (Burnout)"
    elif score < 7.5:
        return "🟡 Moderate"
    else:
        return "✅ Healthy"

# Apply category
df["category"] = df["prediction(wellbeing_score)"].apply(categorize)

# -------- Main Function --------
def detailed_report(user_id):
    user_id = user_id.strip().lower()
    match = df[df["user_id_clean"] == user_id]

    if match.empty:
        return "❌ User not found", "", "", None

    row = match.iloc[-1]
    score = row["prediction(wellbeing_score)"]

    # Raw metrics
    HRV = row["HRV"]
    skin_conductance = row["skin_conductance"]
    sleep_quality = row["sleep_quality"]
    sleep_duration = row["sleep_duration"]
    anxiety = row["anxiety_level"]
    screen_time = row["screen_time"]
    interactions = row["social_interactions"]

    # Metrics block
    predictions_text = (
        f"📊 Raw Sensor & Behavioral Metrics:\n"
        f"- HRV: {HRV:.1f}\n"
        f"- Skin Conductance: {skin_conductance:.2f}\n"
        f"- Sleep Quality: {sleep_quality:.2f}\n"
        f"- Sleep Duration: {sleep_duration:.1f} hours\n"
        f"- Anxiety Level: {anxiety:.2f}\n"
        f"- Social Interactions: {interactions:.2f}\n"
        f"- Screen Time: {screen_time:.0f} minutes"
    )

    label = categorize(score)
    mental_status = f"🧠 Mental Health Status: {label}\n📈 Wellbeing Score: {score:.2f}"

    # Recommendations based on score
    recs = []

    if label.startswith("✅"):
        recs.append("👍 You're doing great! Keep up healthy habits.")
        if sleep_quality >= 0.8 and HRV >= 70:
            recs.append("💤 Excellent sleep recovery and heart health.")
        recs.append("🎯 Keep your routine consistent to maintain your wellbeing.")

    elif label.startswith("🟡"):
        recs.append("🕓 You’re in a moderate state. Time to balance things out.")
        if HRV < 50:
            recs.append("🧘 Consider mindfulness to improve HRV.")
        if screen_time > 300:
            recs.append("📵 Reduce screen time especially before bed.")
        if sleep_duration < 6:
            recs.append("🛌 Try extending your sleep for better recovery.")

    elif label.startswith("⚠️"):
        recs.append("❗️Warning signs detected. You may be at risk.")
        recs.append("🧘 Start mindfulness or breathing exercises.")
        if sleep_quality < 0.5 or sleep_duration < 6:
            recs.append("🛌 Improve sleep hygiene urgently.")
        if anxiety >= 3.5:
            recs.append("💡 Break long work hours and monitor anxiety.")
        recs.append("🩺 Consider talking to a professional.")

    rec_text = "💡 Personalized Recommendations:\n" + "\n".join(recs)

    # Mini chart for visual summary
    fig, ax = plt.subplots()
    metrics = {
        "HRV": HRV,
        "Sleep Quality": sleep_quality,
        "Sleep Duration": sleep_duration,
        "Screen Time (min)": screen_time,
        "Anxiety": anxiety,
        "Interactions": interactions
    }
    ax.barh(list(metrics.keys()), list(metrics.values()), color="cornflowerblue")
    ax.set_title("📊 User Metrics Overview")
    ax.invert_yaxis()
    fig.tight_layout()

    return predictions_text, mental_status, rec_text, fig

# -------- Gradio Interface --------
gr.Interface(
    fn=detailed_report,
    inputs=gr.Textbox(label="🔎 Enter User ID"),
    outputs=[
        gr.Textbox(label="📋 Metrics Summary", lines=6),
        gr.Textbox(label="🧠 Mental Health Assessment", lines=2),
        gr.Textbox(label="💡 Personalized Recommendations", lines=6),
        gr.Plot(label="📊 Visual Summary")
    ],
    title="🧠 Personalized Mental Health Checker",
    description="Enter a user ID to analyze physiological and behavioral data and receive tailored suggestions."
).launch()
