"""Оценка стоимости жилья: веб-приложение к учебному проекту (PyTorch, California Housing)."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

st.set_page_config(page_title="Оценка стоимости жилья", page_icon="🏘️", layout="wide")

SEED = 42
TARGET = "MedHouseVal"
DB_FILE = os.environ.get("HOUSING_DB", "housing_users.db")
LABELS = {
    "MedInc": "Медианный доход (в $10 000)",
    "HouseAge": "Возраст жилья (лет)",
    "AveRooms": "Среднее число комнат",
    "AveBedrms": "Среднее число спален",
    "Population": "Население района",
    "AveOccup": "Жильцов на дом",
    "Latitude": "Широта",
    "Longitude": "Долгота",
}
ARCHITECTURES = {
    "Мелкая: 32": (32,),
    "Средняя: 64 → 32": (64, 32),
    "Глубокая: 128 → 64 → 32": (128, 64, 32),
}

# ---------------------------------------------------------------- аккаунты (SQLite)


def query(sql, args=(), one=False, write=False):
    with closing(sqlite3.connect(DB_FILE)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sql, args)
        if write:
            conn.commit()
            return cur.lastrowid
        rows = cur.fetchall()
    return (rows[0] if rows else None) if one else rows


def init_db():
    with closing(sqlite3.connect(DB_FILE)) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS accounts(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                login TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name TEXT NOT NULL DEFAULT '',
                secret TEXT NOT NULL,
                joined TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS estimates(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                made_at TEXT NOT NULL,
                inputs TEXT NOT NULL,
                price REAL NOT NULL);
            """
        )
        conn.commit()


def _digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def make_secret(password):
    salt = secrets.token_hex(16)
    return f"{salt}${_digest(password, salt)}"


def check_secret(password, stored):
    salt, digest = stored.split("$")
    return hmac.compare_digest(_digest(password, salt), digest)


def password_problem(pw):
    if len(pw) < 8 or not re.search(r"\d", pw) or not re.search(r"[^\W\d_]", pw):
        return "Пароль: минимум 8 символов, буквы и цифры."
    return None


def sign_up(login, email, name, pw, pw2):
    login, email = login.strip(), email.strip().lower()
    if not re.fullmatch(r"\w{3,20}", login):
        return "Логин: 3–20 символов (буквы, цифры, _)."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return "Некорректный email."
    if pw != pw2:
        return "Пароли не совпадают."
    problem = password_problem(pw)
    if problem:
        return problem
    try:
        query(
            "INSERT INTO accounts(login, email, name, secret, joined) VALUES(?,?,?,?,?)",
            (login, email, name.strip(), make_secret(pw), datetime.now().strftime("%Y-%m-%d")),
            write=True,
        )
    except sqlite3.IntegrityError:
        return "Такой логин или email уже занят."
    return None


def sign_in(login, pw):
    login = login.strip()
    row = query("SELECT * FROM accounts WHERE login=? OR email=?", (login, login.lower()), one=True)
    return row["id"] if row and check_secret(pw, row["secret"]) else None


def show_login():
    st.title("🏘️ Оценка стоимости жилья")
    st.info("Войдите или создайте аккаунт, чтобы открыть приложение.")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        t_in, t_up = st.tabs(["Вход", "Регистрация"])
        with t_in:
            with st.form("sign_in"):
                login = st.text_input("Логин или email")
                pw = st.text_input("Пароль", type="password")
                go = st.form_submit_button("Войти", use_container_width=True)
            if go:
                uid = sign_in(login, pw)
                if uid:
                    st.session_state["uid"] = uid
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль.")
        with t_up:
            with st.form("sign_up"):
                login = st.text_input("Логин")
                name = st.text_input("Имя (необязательно)")
                email = st.text_input("Email")
                pw = st.text_input("Пароль", type="password")
                pw2 = st.text_input("Повторите пароль", type="password")
                go = st.form_submit_button("Создать аккаунт", use_container_width=True)
            if go:
                err = sign_up(login, email, name, pw, pw2)
                if err:
                    st.error(err)
                else:
                    st.success("Готово! Теперь войдите во вкладке «Вход».")


# ---------------------------------------------------------------- модель (PyTorch)


def build_net(n_in, hidden):
    layers, prev = [], n_in
    for size in hidden:
        layers += [nn.Linear(prev, size), nn.ReLU()]
        prev = size
    return nn.Sequential(*layers, nn.Linear(prev, 1))


class TorchMLP:
    """Нейросеть с интерфейсом fit/predict. Стандартизация обучается только на переданной train-части."""

    def __init__(self, hidden=(64, 32), epochs=60, weight_decay=1e-4, lr=1e-3, batch=256):
        self.hidden, self.epochs, self.weight_decay = tuple(hidden), epochs, weight_decay
        self.lr, self.batch = lr, batch

    def fit(self, X, y):
        torch.manual_seed(SEED)
        X = np.asarray(X, dtype="float32")
        self.scaler = StandardScaler().fit(X)
        xs = torch.from_numpy(self.scaler.transform(X).astype("float32"))
        ys = torch.from_numpy(np.asarray(y, dtype="float32").reshape(-1, 1))
        self.net = build_net(xs.shape[1], self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        loader = DataLoader(TensorDataset(xs, ys), batch_size=self.batch, shuffle=True)
        self.losses = []
        for _ in range(self.epochs):
            self.net.train()
            total = 0.0
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(xb)
            self.losses.append(total / len(xs))
        return self

    def predict(self, X):
        self.net.eval()
        xs = torch.from_numpy(self.scaler.transform(np.asarray(X, dtype="float32")).astype("float32"))
        with torch.no_grad():
            return self.net(xs).numpy().ravel()


@st.cache_data
def load():
    return fetch_california_housing(as_frame=True).frame


@st.cache_data(show_spinner=False)
def compare_models(hidden, epochs, wd, k):
    df = load()
    X, y = df.drop(columns=TARGET), df[TARGET]
    makers = {
        "Среднее по train (baseline)": lambda: DummyRegressor(),
        "LinearRegression": lambda: LinearRegression(),
        "RandomForest (60 деревьев)": lambda: RandomForestRegressor(60, n_jobs=-1, random_state=SEED),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
        "Нейросеть (PyTorch)": lambda: TorchMLP(hidden, epochs, wd),
    }
    rows = []
    for name, make in makers.items():
        scores = []
        for tr, va in KFold(k, shuffle=True, random_state=SEED).split(X):
            pred = make().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
            true = y.iloc[va]
            scores.append((r2_score(true, pred), mean_absolute_error(true, pred),
                           mean_squared_error(true, pred) ** 0.5))
        m, s = np.mean(scores, axis=0), np.std(scores, axis=0)
        rows.append({"Модель": name, "R²": f"{m[0]:.3f} ± {s[0]:.3f}",
                     "MAE": f"{m[1]:.3f} ± {s[1]:.3f}", "RMSE": f"{m[2]:.3f} ± {s[2]:.3f}",
                     "MAE_num": m[1]})
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def fit_holdout(hidden, epochs, wd):
    df = load()
    X_tr, X_te, y_tr, y_te = train_test_split(
        df.drop(columns=TARGET), df[TARGET], test_size=0.2, random_state=SEED)
    return TorchMLP(hidden, epochs, wd).fit(X_tr, y_tr), X_te, y_te


# ---------------------------------------------------------------- приложение

init_db()
acc = None
if "uid" in st.session_state:
    acc = query("SELECT * FROM accounts WHERE id=?", (st.session_state["uid"],), one=True)
if acc is None:
    st.session_state.pop("uid", None)
    show_login()
    st.stop()

uid = acc["id"]
df = load()
features = [c for c in df.columns if c != TARGET]

st.title("🏘️ Оценка стоимости жилья")
st.caption("California Housing · нейросеть PyTorch · 5-fold и отложенная выборка 80/20")

st.sidebar.markdown(f"👤 **{acc['name'] or acc['login']}**")
if st.sidebar.button("Выйти", use_container_width=True):
    st.session_state.clear()
    st.rerun()
st.sidebar.divider()
st.sidebar.header("Параметры модели")
arch = st.sidebar.selectbox("Архитектура", list(ARCHITECTURES), index=1)
epochs = st.sidebar.slider("Эпохи", 10, 100, 60, step=10)
wd = st.sidebar.select_slider("Weight decay (L2)", [0.0, 1e-5, 1e-4, 1e-3], value=1e-4)
k = st.sidebar.slider("K (число фолдов)", 3, 10, 5)
hidden = ARCHITECTURES[arch]

t_data, t_cmp, t_test, t_pred, t_prof = st.tabs(
    ["📊 Данные", "🧪 Сравнение моделей", "🎯 Тест и ошибки", "🔮 Оценка", "👤 Профиль"])

with t_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Районов", f"{len(df):,}")
    c2.metric("Признаков", len(features))
    c3.metric("Средняя цена", f"${df[TARGET].mean() * 100_000:,.0f}")
    capped = (df[TARGET] >= 5.0).mean() * 100
    st.caption(f"У {capped:.1f}% районов цена ровно 5.0 (≈ $500 000): значение в датасете обрезано сверху, "
               "поэтому дорогие районы модель оценивает хуже.")
    left, right = st.columns(2)
    with left:
        st.write("Распределение цены (в $100 000)")
        hist, edges = np.histogram(df[TARGET], bins=30)
        st.bar_chart(pd.DataFrame({"Районов": hist}, index=np.round(edges[:-1], 2)))
    with right:
        st.write("Корреляция признаков с ценой")
        st.bar_chart(df.corr()[TARGET].drop(TARGET).sort_values())
    st.write("Карта районов (выборка 3000)")
    st.map(df.sample(3000, random_state=SEED).rename(columns={"Latitude": "latitude", "Longitude": "longitude"}),
           size=60)
    st.dataframe(df.describe().T, use_container_width=True)

with t_cmp:
    st.write(f"Нейросеть: 8 → {' → '.join(map(str, hidden))} → 1. Все модели оцениваются на одних и тех же {k} фолдах.")
    if st.button("▶️ Запустить сравнение"):
        with st.spinner("Обучаем модели, это займёт около минуты..."):
            table = compare_models(hidden, epochs, wd, k)
        st.dataframe(table.drop(columns="MAE_num"), use_container_width=True, hide_index=True)
        st.bar_chart(table.set_index("Модель")["MAE_num"])
        st.caption("MAE в единицах $100 000: 0.4 ≈ ошибка $40 000. Среднее ± std по фолдам.")
    else:
        st.info("Нажмите кнопку: сравним нейросеть с baseline и классическими методами.")

with t_test:
    with st.spinner("Обучаем модель на 80% данных..."):
        model, X_te, y_te = fit_holdout(hidden, epochs, wd)
    pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, pred)
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{r2_score(y_te, pred):.3f}")
    m2.metric("MAE", f"${mae * 100_000:,.0f}")
    m3.metric("RMSE", f"${mean_squared_error(y_te, pred) ** 0.5 * 100_000:,.0f}")
    left, right = st.columns(2)
    with left:
        st.write("Ошибка на обучении (MSE по эпохам)")
        st.line_chart(pd.Series(model.losses, name="MSE"))
    with right:
        st.write("Остатки: прогноз − факт")
        resid = pred - y_te.to_numpy()
        hist, edges = np.histogram(resid, bins=40)
        st.bar_chart(pd.DataFrame({"Районов": hist}, index=np.round(edges[:-1], 2)))
    st.write("10 районов с наибольшей ошибкой")
    worst = X_te.assign(Факт=y_te, Прогноз=pred, Ошибка=np.abs(resid)).nlargest(10, "Ошибка")
    st.dataframe(worst.round(2), use_container_width=True)

with t_pred:
    st.write("Модель обучена на 80% данных. Задайте характеристики района:")
    model, _, _ = fit_holdout(hidden, epochs, wd)
    cols = st.columns(2)
    values = {}
    for i, name in enumerate(features):
        lo, hi = float(df[name].quantile(0.01)), float(df[name].quantile(0.99))
        if name in ("Latitude", "Longitude"):
            lo, hi = float(df[name].min()), float(df[name].max())
        values[name] = cols[i % 2].slider(LABELS[name], lo, hi, float(df[name].median()))
    if st.button("💰 Оценить стоимость"):
        price = float(model.predict(pd.DataFrame([values]))[0]) * 100_000
        query("INSERT INTO estimates(account_id, made_at, inputs, price) VALUES(?,?,?,?)",
              (uid, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), json.dumps(values), price), write=True)
        st.success(f"Оценка медианной стоимости района: **${price:,.0f}**")
        st.caption("Это оценка для района по данным 1990 года, а не цена конкретного дома. Результат сохранён в истории.")

with t_prof:
    history = query("SELECT made_at, inputs, price FROM estimates WHERE account_id=? ORDER BY id DESC", (uid,))
    p1, p2, p3 = st.columns(3)
    p1.metric("Логин", acc["login"])
    p2.metric("С нами с", acc["joined"])
    p3.metric("Оценок сделано", len(history))
    left, right = st.columns(2)
    with left:
        with st.form("name_form"):
            new_name = st.text_input("Имя", value=acc["name"])
            if st.form_submit_button("Сохранить имя", use_container_width=True):
                query("UPDATE accounts SET name=? WHERE id=?", (new_name.strip(), uid), write=True)
                st.rerun()
    with right:
        with st.form("pw_form", clear_on_submit=True):
            old = st.text_input("Текущий пароль", type="password")
            new = st.text_input("Новый пароль", type="password")
            new2 = st.text_input("Повторите новый пароль", type="password")
            if st.form_submit_button("Сменить пароль", use_container_width=True):
                if not check_secret(old, acc["secret"]):
                    st.error("Текущий пароль неверный.")
                elif new != new2:
                    st.error("Новые пароли не совпадают.")
                elif password_problem(new):
                    st.error(password_problem(new))
                else:
                    query("UPDATE accounts SET secret=? WHERE id=?", (make_secret(new), uid), write=True)
                    st.success("Пароль изменён.")
    st.markdown("#### История оценок")
    if history:
        table = pd.DataFrame([
            {"Дата": h["made_at"], "Цена, $": round(h["price"]),
             **{k_: round(v, 2) for k_, v in json.loads(h["inputs"]).items()}}
            for h in history
        ])
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.info("Пока пусто. Сделайте первую оценку на вкладке «Оценка».")
