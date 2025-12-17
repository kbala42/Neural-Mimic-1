import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.neural_network import MLPRegressor

# -----------------------------
# 0. Page Config & The Hook
# -----------------------------
st.set_page_config(page_title="Case 16: The Neural Mimic", page_icon="🧠", layout="wide")

st.title("🧠 Case 16: The Neural Mimic")
st.markdown("""
**Detective Watson's Diary - January 15, 1896**

*"Moriarty's machine is a black box. We can't open it. But Holmes has a method he calls 'The Impersonator'
He says he can replicate the machine's behavior.
But be careful, Watson! Our investigation budget is limited, and choosing the wrong 'Detective' (Model) could lead us to disaster."*

**Mission:** Gather evidence, hire the right detective, and solve Moriarty's machine mystery within budget.
""")
st.markdown("---")

# -----------------------------
# 1. Sidebar - Inquiry Method
# -----------------------------
st.sidebar.header("🕵️‍♂️ Investigation Room")

mode = st.sidebar.radio(
    "How will you proceed?",
    ["1. Evidence Room: Data Collection",
     "2. The Imitator's Mind: Understanding the Model",
     "3. Finale: Budgeted Investigation"]
)

# Secret System (Ground Truth)
if 'true_m' not in st.session_state:
    st.session_state['true_m'] = 1.5
    st.session_state['true_k'] = 3.0
    st.session_state['true_c'] = 0.2

def physics_step(m, k, c, x, v, u, dt=0.1):
    a = (u - c*v - k*x) / m
    v_next = v + a * dt
    x_next = x + v_next * dt
    return x_next, v_next

# -----------------------------
# MOD 1 & 2: TRAINING AND ANALYSIS
# -----------------------------
if mode in ["1. Evidence Room: Data Collection", "2. The Imitator's Mind: Understanding the Model"]:
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 Evidence Gathering Method")
    data_strategy = st.sidebar.selectbox("Query Tactics:",
                                         ["The Victim's Last Moments (Gentle/Sinus)",
                                          "Cross-Examination of the Suspect (Hard/Square)"])
    
    n_samples = st.sidebar.slider("Number of Evidence to Collect", 100, 2000, 500)
    
    st.sidebar.subheader("🧠 Detective Selection (Model)")
    model_type = st.sidebar.selectbox("Who are you going to hire?",
                                      ["Inspector Lestrade (Simple/Fast)",
                                       "Sherlock Holmes (Balanced)",
                                       "Mycroft Holmes (Genius but Obsessed)"])
    
    if "Lestrade" in model_type: 
        hidden = (8,8)
    elif "Sherlock" in model_type: 
        hidden = (32,32)
    else: 
        hidden = (100,100,100) # Mycroft (Overfitting risk)

    if st.sidebar.button("🔍 Gather Evidence and Train the Detective"):
        
        # Data Collection
        X, Y = [], []
        x, v = 0.0, 0.0
        m, k, c = 1.5, 3.0, 0.2
        
        # Strateji belirleme
        is_gentle = "Gentle" in data_strategy or "Nazik" in data_strategy
        
        for i in range(n_samples):
            if is_gentle: 
                u = 2.0 * np.sin(0.1 * i) # Simple sine
            else: 
                u = np.random.uniform(-5, 5) # Hard/Random
                
            x_next, v_next = physics_step(m, k, c, x, v, u)
            X.append([x, v, u])
            Y.append([x_next, v_next])
            
            x, v = x_next, v_next
            # Reset if unstable during data collection
            if abs(x) > 5: x, v = 0, 0
            
        # Education
        with st.spinner("🧠 Detective Thinking..."):
            nn = MLPRegressor(hidden_layer_sizes=hidden, max_iter=2000, random_state=42)
            nn.fit(X, Y)
            st.session_state['nn_model'] = nn
            st.session_state['model_name'] = model_type
            st.success(f"{model_type} is ready for the task!")

# -----------------------------
# VISUALIZATION (Mode 2: The Imitator's Mind)
# -----------------------------
if mode == "2. The Imitator's Mind: Understanding the Model" and 'nn_model' in st.session_state:
    st.subheader("🧠 The Imitator's Mind (Decision Surface)")
    
    # Creating a Decision Surface
    x_grid = np.linspace(-2, 2, 50)
    v_grid = np.linspace(-2, 2, 50)
    X_mesh, V_mesh = np.meshgrid(x_grid, v_grid)
    U_fixed = 0.0 # What is it thinking when there is no force?
    
    # Grid Prediction
    Inputs = np.c_[X_mesh.ravel(), V_mesh.ravel(), np.full(X_mesh.size, U_fixed)]
    Preds = st.session_state['nn_model'].predict(Inputs)
    X_next_mesh = Preds[:, 0].reshape(X_mesh.shape)
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    c = ax.contourf(X_mesh, V_mesh, X_next_mesh, levels=20, cmap="viridis")
    plt.colorbar(c, label="Predicted Next Position")
    ax.set_xlabel("Current Position (x)")
    ax.set_ylabel("Current Speed (v)")
    ax.set_title(f"{st.session_state['model_name']} Mind Map")
    st.pyplot(fig)
    
    model_name = st.session_state['model_name']
    if "Mycroft" in model_name:
        st.warning("⚠️ **Mycroft's Mind:** The map is very bumpy (noisy). This is a sign of 'Overfitting'. He's fixated on every detail!")
    elif "Lestrade" in model_name:
        st.info("ℹ️ **Lestrade's Mind:** The map is very flat and simple. It may be missing details (Underfitting).")
    else:
        st.success("✅ **Sherlock's Mind:** Balanced and smooth transition. High ability to generalize.")

# -----------------------------
# TEST SCENE (Mode 1)
# -----------------------------
elif mode == "1. Evidence Room: Data Collection" and 'nn_model' in st.session_state:
    st.subheader("🕵️‍♂️ Test Scene")
    t_arr = np.linspace(0, 10, 100)
    x_true, x_pred = [], []
    xt, vt = 0,0; xp, vp = 0,0
    
    for i in range(100):
        u = 2.0 if i < 50 else -2.0 # Square Wave Test
        
        xt, vt = physics_step(1.5, 3.0, 0.2, xt, vt, u)
        x_true.append(xt)
        
        # Prediction needs correct shape
        input_vec = np.array([[xp, vp, u]])
        p = st.session_state['nn_model'].predict(input_vec)[0]
        xp, vp = p[0], p[1]
        x_pred.append(xp)
        
    fig, ax = plt.subplots()
    ax.plot(t_arr, x_true, label="True (Reality)")
    ax.plot(t_arr, x_pred, 'r--', label="Prediction (Detective)")
    ax.legend()
    st.pyplot(fig)

# -----------------------------
# MOD 3: BUDGETARY INVESTIGATION (Final)
# -----------------------------
elif mode == "3. Finale: Budgeted Investigation":
    st.sidebar.error("Mod: Resource Management")
    st.markdown("### 💰 Your Budget: 1000 Points")
    
    col1, col2 = st.columns(2)
    with col1:
        data_choice = st.selectbox("Data Collection Method", ["Gentle Query (Cheap)", "Cross Query (Expensive)"])
        n_data = st.slider("Data Amount", 100, 1000, 500)
        
        is_gentle = "Gentle" in data_choice
        data_cost = n_data * (1 if is_gentle else 3)
        st.write(f"Data Cost: **{data_cost} Points**")
        
    with col2:
        model_choice = st.selectbox("Detective Selection", 
                                    ["Lestrade (100 Points)", "Sherlock (300 Points)", "Mycroft (500 Points)"])
        
        if "Lestrade" in model_choice: model_cost = 100
        elif "Sherlock" in model_choice: model_cost = 300
        else: model_cost = 500
            
        st.write(f"Detective Cost: **{model_cost} Points**")
        
    total_cost = data_cost + model_cost
    remaining = 1000 - total_cost
    
    st.metric("Remaining Budget", f"{remaining} Points", delta=f"-{total_cost}", delta_color="inverse")
    
    if remaining < 0:
        st.error("🚨 **BUDGET EXCEEDED!** Choose a cheaper method or detective.")
    else:
        if st.button("⚖️ Case Closed (See Results)"):
            # Simple Simulation Logic (Scoring instead of real training)
            # Objective: To give the student a sense of trade-off.
            score = 100
            
            if is_gentle: 
                score -= 30 # Insufficient data for "Gentle"
            
            if "Lestrade" in model_choice: 
                score -= 20 # Simple model
                
            if "Mycroft" in model_choice and n_data < 500: 
                score -= 40 # Mycroft does nonsense with little data (Overfit)
            
            if score > 80:
                st.balloons()
                st.success("🏆 **PERFECT RESULT!** You used resources wisely and found the right balance.")
            elif score > 50:
                st.warning("⚠️ **ACCEPTABLE.** The case has been solved, but some evidence is missing.")
            else:
                st.error("❌ **FAILED.** Wrong strategy. Either the data was insufficient or the model was not suitable for the situation.")

# -----------------------------
# Strategy Notes
# -----------------------------
with st.expander("📚 Holmes's Strategy Notes"):
    st.markdown("""
    **The Art of Detective Work (Engineering):**
    * **Lestrade:** Works even with small amounts of data, but cannot see complex patterns.
    * **Mycroft:** He's very intelligent, but if you give him too little data, he'll make connections that don't exist (Extreme Learning).
    * **Budget:** In real life, we don't have unlimited processing power and time. The most expensive model isn't always the best.
    """)