import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.spatial import HalfspaceIntersection, ConvexHull

st.set_page_config(page_title="Симплекс-метод: 2D и 3D", layout="wide")
st.title("📐 Визуализация симплекс-метода на многоугольнике и многограннике")


def solve_simplex(c, A, b):
    m, n = A.shape
    tableau = np.zeros((m + 1, n + m + 1))
    tableau[:m, :n] = A
    tableau[:m, n:n + m] = np.eye(m)
    tableau[:m, -1] = b
    tableau[m, :n] = -c

    basis = list(range(n, n + m))
    history = []

    while True:
        pt = np.zeros(n)
        for r_idx, var_idx in enumerate(basis):
            if var_idx < n:
                pt[var_idx] = tableau[r_idx, -1]
        z_val = tableau[m, -1]

        col = int(np.argmin(tableau[m, :-1]))
        if tableau[m, col] >= -1e-9:
            history.append({
                "point": pt.copy(),
                "z": z_val,
                "tableau": tableau.copy(),
                "basis": basis.copy(),
                "pivot": None,
                "status": "Оптимум достигнут!"
            })
            break

        ratios = []
        for i in range(m):
            if tableau[i, col] > 1e-9:
                ratios.append(tableau[i, -1] / tableau[i, col])
            else:
                ratios.append(np.inf)
        row = int(np.argmin(ratios))
        if ratios[row] == np.inf:
            history.append({
                "point": pt.copy(),
                "z": z_val,
                "tableau": tableau.copy(),
                "basis": basis.copy(),
                "pivot": None,
                "status": "Целевая функция не ограничена сверху!"
            })
            break

        history.append({
            "point": pt.copy(),
            "z": z_val,
            "tableau": tableau.copy(),
            "basis": basis.copy(),
            "pivot": (row, col),
            "status": f"Переход: x{col + 1} входит в базис, x{basis[row] + 1} выходит"
        })

        pivot_val = tableau[row, col]
        tableau[row, :] /= pivot_val
        for i in range(m + 1):
            if i != row:
                tableau[i, :] -= tableau[i, col] * tableau[row, :]
        basis[row] = col

    return history


def render_tableau(step_data, n_vars, n_cons):
    tab = step_data["tableau"]
    basis = step_data["basis"]
    pivot = step_data["pivot"]

    cols = [f"x{i + 1}" for i in range(n_vars + n_cons)] + ["Своб. член (b)"]
    rows = [f"x{b + 1}" for b in basis] + ["Оценки (Δ)"]
    df = pd.DataFrame(np.round(tab, 2), index=rows, columns=cols)

    def highlight_pivot(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        if pivot is not None:
            r, c = pivot
            styles.iloc[r, :] = "background-color: rgba(255, 165, 0, 0.2);"
            styles.iloc[:, c] = "background-color: rgba(255, 165, 0, 0.2);"
            styles.iloc[r, c] = "background-color: rgba(255, 75, 75, 0.5); font-weight: bold;"
        return styles

    st.dataframe(df.style.apply(highlight_pivot, axis=None), use_container_width=True)
    if pivot is not None:
        st.caption(
            f"🟠 Оранжевым выделены разрешающая строка и столбец. "
            f"🔴 Красным — разрешающий элемент ({tab[pivot[0], pivot[1]]:.2f})."
        )


def get_2d_polygon_vertices(A, b):
    A_full = np.vstack([A, [-1, 0], [0, -1]])
    b_full = np.concatenate([b, [0, 0]])
    halfspaces = np.hstack([A_full, -b_full[:, None]])
    hs = HalfspaceIntersection(halfspaces, np.array([1e-4, 1e-4]))
    pts = hs.intersections
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return pts[np.argsort(angles)]


tab2d, tab3d = st.tabs(["📊 2D: Многоугольник", "🧊 3D: Многогранник (вращаемый)"])

# ==================== ВКЛАДКА 1: 2D ====================
with tab2d:
    col_cfg, col_vis = st.columns([1, 2])
    with col_cfg:
        st.subheader("Параметры задачи (2D)")
        st.markdown("Максимизация $Z = c_1 x_1 + c_2 x_2$")
        c1 = st.number_input("Коэффициент c₁", value=3.0, step=0.5, key="2d_c1")
        c2 = st.number_input("Коэффициент c₂", value=5.0, step=0.5, key="2d_c2")

        st.markdown("**Ограничения (≤):**")
        b1 = st.number_input("1) x₁ ≤", value=4.0, min_value=0.5, step=0.5)
        b2 = st.number_input("2) 2x₂ ≤", value=12.0, min_value=0.5, step=0.5)
        b3 = st.number_input("3) 3x₁ + 2x₂ ≤", value=18.0, min_value=0.5, step=0.5)

        c_2d = np.array([c1, c2])
        A_2d = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]])
        b_2d = np.array([b1, b2, b3])

        hist_2d = solve_simplex(c_2d, A_2d, b_2d)
        step_2d = st.slider("Шаг алгоритма (2D)", 0, len(hist_2d) - 1, 0, key="slider_2d")
        st.info(f"**Статус:** {hist_2d[step_2d]['status']}")

    with col_vis:
        curr = hist_2d[step_2d]
        poly = get_2d_polygon_vertices(A_2d, b_2d)

        fig2d = go.Figure()
        fig2d.add_trace(go.Scatter(
            x=np.append(poly[:, 0], poly[0, 0]),
            y=np.append(poly[:, 1], poly[0, 1]),
            fill="toself",
            fillcolor="rgba(100, 180, 255, 0.35)",
            line=dict(color="royalblue", width=2),
            name="Область допустимых решений"
        ))

        x_range = np.linspace(0, max(poly[:, 0]) * 1.2 + 1, 100)
        if abs(c2) > 1e-6:
            y_level = (curr["z"] - c1 * x_range) / c2
            fig2d.add_trace(go.Scatter(
                x=x_range,
                y=y_level,
                mode="lines",
                line=dict(color="green", dash="dash", width=2),
                name=f"Линия уровня Z = {curr['z']:.2f}"
            ))

        path_pts = np.array([h["point"] for h in hist_2d[:step_2d + 1]])
        fig2d.add_trace(go.Scatter(
            x=path_pts[:, 0],
            y=path_pts[:, 1],
            mode="lines+markers",
            line=dict(color="red", width=3),
            marker=dict(size=9, color="red"),
            name="Путь симплекс-метода"
        ))

        fig2d.add_trace(go.Scatter(
            x=[curr["point"][0]],
            y=[curr["point"][1]],
            mode="markers",
            marker=dict(size=14, color="gold", line=dict(color="black", width=2)),
            name=f"Текущая вершина ({curr['point'][0]:.2f}, {curr['point'][1]:.2f})"
        ))

        fig2d.update_layout(
            height=450,
            xaxis=dict(title="x₁", range=[-0.3, max(poly[:, 0]) * 1.2 + 0.5]),
            yaxis=dict(title="x₂", range=[-0.3, max(poly[:, 1]) * 1.2 + 0.5]),
            title=f"Шаг {step_2d}: Вершина ({curr['point'][0]:.2f}, {curr['point'][1]:.2f}) | Z = {curr['z']:.2f}"
        )
        st.plotly_chart(fig2d, use_container_width=True)

        st.markdown("**Текущая симплекс-таблица:**")
        render_tableau(curr, 2, 3)

# ==================== ВКЛАДКА 2: 3D ====================
with tab3d:
    col_cfg3, col_vis3 = st.columns([1, 2])
    with col_cfg3:
        st.subheader("Параметры задачи (3D)")
        st.markdown("Максимизация $Z = c_1 x_1 + c_2 x_2 + c_3 x_3$")
        c3_1 = st.number_input("Коэффициент c₁", value=3.0, step=0.5, key="3d_c1")
        c3_2 = st.number_input("Коэффициент c₂", value=4.0, step=0.5, key="3d_c2")
        c3_3 = st.number_input("Коэффициент c₃", value=5.0, step=0.5, key="3d_c3")

        st.markdown("**Ограничения многогранника (≤):**")
        r1 = st.number_input("1) x₁ + x₂ + x₃ ≤", value=6.0, min_value=1.0, step=0.5)
        r2 = st.number_input("2) 2x₁ + x₂ ≤", value=8.0, min_value=1.0, step=0.5)
        r3 = st.number_input("3) x₂ + 2x₃ ≤", value=8.0, min_value=1.0, step=0.5)

        c_3d = np.array([c3_1, c3_2, c3_3])
        A_3d = np.array([
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0]
        ])
        b_3d = np.array([r1, r2, r3])

        hist_3d = solve_simplex(c_3d, A_3d, b_3d)
        step_3d = st.slider("Шаг алгоритма (3D)", 0, len(hist_3d) - 1, 0, key="slider_3d")
        st.info(f"**Статус:** {hist_3d[step_3d]['status']}")

    with col_vis3:
        curr3 = hist_3d[step_3d]

        A_3d_full = np.vstack([A_3d, [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
        b_3d_full = np.concatenate([b_3d, [0, 0, 0]])
        hs3 = HalfspaceIntersection(
            np.hstack([A_3d_full, -b_3d_full[:, None]]),
            np.array([1e-4, 1e-4, 1e-4])
        )
        verts = hs3.intersections
        hull = ConvexHull(verts)

        fig3d = go.Figure()

        fig3d.add_trace(go.Mesh3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            i=hull.simplices[:, 0],
            j=hull.simplices[:, 1],
            k=hull.simplices[:, 2],
            opacity=0.25,
            color="skyblue",
            name="Многогранник ОДР",
            flatshading=True
        ))

        fig3d.add_trace(go.Scatter3d(
            x=verts[:, 0],
            y=verts[:, 1],
            z=verts[:, 2],
            mode="markers",
            marker=dict(size=4, color="blue"),
            name="Вершины многогранника"
        ))

        path3 = np.array([h["point"] for h in hist_3d[:step_3d + 1]])
        fig3d.add_trace(go.Scatter3d(
            x=path3[:, 0],
            y=path3[:, 1],
            z=path3[:, 2],
            mode="lines+markers",
            line=dict(color="red", width=7),
            marker=dict(size=6, color="red"),
            name="Путь симплекса"
        ))

        fig3d.add_trace(go.Scatter3d(
            x=[curr3["point"][0]],
            y=[curr3["point"][1]],
            z=[curr3["point"][2]],
            mode="markers",
            marker=dict(size=10, color="gold", line=dict(color="black", width=2)),
            name="Текущая вершина"
        ))

        fig3d.update_layout(
            height=500,
            scene=dict(xaxis_title="x₁", yaxis_title="x₂", zaxis_title="x₃"),
            title=f"Шаг {step_3d}: ({curr3['point'][0]:.2f}, {curr3['point'][1]:.2f}, {curr3['point'][2]:.2f}) | Z = {curr3['z']:.2f}"
        )
        st.plotly_chart(fig3d, use_container_width=True)
        st.markdown("Текущая симплекс-таблица:")
        render_tableau(curr3, 3, 3)