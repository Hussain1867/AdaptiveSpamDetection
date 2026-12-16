# Purpose: Verify the functionality of core project libraries and development dependencies.
# Use small controlled examples and temporary resources without modifying project datasets.

import numpy as np
import pandas as pd
import joblib
import sqlite3
import pytest
import requests
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread


def create_model():
    model = make_pipeline(
        CountVectorizer(),
        MultinomialNB()
    )

    messages = [
        "Win free cash",
        "Claim your prize",
        "See you tomorrow",
        "Coming home tonight"
    ]

    labels = ["spam", "spam", "ham", "ham"]

    model.fit(messages, labels)
    return model


# TEST 1: NumPy
def test_numpy():
    data = np.array([5, 10, 15, 20, 25])
    assert np.sum(data) == 75
    assert np.mean(data) == 15


# TEST 2: Pandas
def test_pandas():
    df = pd.DataFrame({
        "message": ["Win cash", "Hello"],
        "label": ["spam", "ham"]
    })

    assert df.shape == (2, 2)
    assert df["label"].value_counts()["spam"] == 1


# TEST 3: Scikit-learn
def test_sklearn():
    model = create_model()

    assert model.predict(["Win cash"])[0] == "spam"
    assert model.predict(["See you tomorrow"])[0] == "ham"


# TEST 4: Joblib
def test_joblib(tmp_path):
    model = create_model()
    path = tmp_path / "test_model.joblib"

    joblib.dump(model, path)
    loaded = joblib.load(path)

    assert path.exists()
    assert loaded.predict(["Win cash"])[0] == "spam"


# TEST 5: Verify graph creation using a temporary output file
def test_matplotlib(tmp_path):
    path = tmp_path / "test_graph.png"

    fig, ax = plt.subplots()
    ax.bar(["Spam", "Ham"], [2, 2])
    ax.set_title("Test Dataset")
    fig.savefig(path)
    plt.close(fig)

    assert path.exists()
    assert path.stat().st_size > 0


# TEST 6: Verify database operations using an in-memory database
def test_sqlite():
    conn = sqlite3.connect(":memory:")

    try:
        conn.execute(
            "CREATE TABLE feedback (message TEXT, label TEXT)"
        )

        conn.execute(
            "INSERT INTO feedback VALUES (?, ?)",
            ("Win cash", "spam")
        )

        result = conn.execute(
            "SELECT label FROM feedback"
        ).fetchone()

        assert result[0] == "spam"

    finally:
        conn.close()


# TEST 7: Pytest
def test_pytest():
    assert 0.1 + 0.2 == pytest.approx(0.3)

    with pytest.raises(ZeroDivisionError):
        1 / 0


# TEST 8: Verify HTTP requests using a local test server
def test_requests():

    class Handler(BaseHTTPRequestHandler):

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"API working")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:

        thread = Thread(
            target=server.serve_forever,
            daemon=True
        )

        thread.start()

        try:
            with requests.Session() as session:
                session.trust_env = False

                response = session.get(
                    f"http://127.0.0.1:{server.server_port}",
                    timeout=5
                )

                assert response.status_code == 200
                assert response.text == "API working"

        finally:
            server.shutdown()
            thread.join()

