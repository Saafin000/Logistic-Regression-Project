import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_blobs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

plt.style.use('fivethirtyeight')

# =========================
# Functions
# =========================
def load_initial_graph(dataset, ax):
    if dataset == "Binary":
        X, y = make_blobs(n_features=2, centers=2, random_state=6)
    else:
        X, y = make_blobs(n_features=2, centers=3, random_state=2)

    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='rainbow')
    return X, y


def draw_meshgrid(X):
    a = np.arange(X[:, 0].min() - 1, X[:, 0].max() + 1, 0.01)
    b = np.arange(X[:, 1].min() - 1, X[:, 1].max() + 1, 0.01)

    XX, YY = np.meshgrid(a, b)
    input_array = np.c_[XX.ravel(), YY.ravel()]
    return XX, YY, input_array


# =========================
# Streamlit UI
# =========================
st.sidebar.title("Logistic Regression Classifier")

dataset = st.sidebar.selectbox("Select Dataset", ("Binary", "Multiclass"))

penalty_ui = st.sidebar.selectbox(
    "Regularization",
    ("l2", "l1", "elasticnet", "none")
)

# Convert UI value properly
penalty = None if penalty_ui == "none" else penalty_ui

solver = st.sidebar.selectbox(
    "Solver",
    ("newton-cg", "lbfgs", "liblinear", "sag", "saga")
)

C = st.sidebar.number_input("C", value=1.0)
max_iter = st.sidebar.number_input("Max Iterations", value=200)

multi_class = st.sidebar.selectbox(
    "Multi Class",
    ("auto", "ovr", "multinomial")
)

l1_ratio = None
if penalty == "elasticnet":
    l1_ratio = st.sidebar.slider("l1 Ratio", 0.0, 1.0, 0.5)

# =========================
# Initial Plot
# =========================
fig, ax = plt.subplots()
X, y = load_initial_graph(dataset, ax)
st.pyplot(fig)

# =========================
# Run Model
# =========================
if st.sidebar.button("Run Algorithm"):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    clf = LogisticRegression(
        penalty=penalty,
        C=C,
        solver=solver,
        max_iter=max_iter,
        multi_class=multi_class,
        l1_ratio=l1_ratio
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    XX, YY, input_array = draw_meshgrid(X)
    labels = clf.predict(input_array)

    fig2, ax2 = plt.subplots()
    ax2.contourf(XX, YY, labels.reshape(XX.shape), alpha=0.5, cmap="rainbow")
    ax2.scatter(X[:, 0], X[:, 1], c=y, cmap="rainbow", edgecolor="k")
    st.pyplot(fig2)

    st.subheader(f"Accuracy: {acc:.2f}")
