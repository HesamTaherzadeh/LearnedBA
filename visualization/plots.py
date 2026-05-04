import numpy as np

try:
    import plotly.graph_objects as go
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False


def plot_points_3d(
    initial_points: np.ndarray,
    optimized_points: np.ndarray,
    title: str = "BA Optimization: 3D Points",
) -> None:
    if not _PLOTLY_AVAILABLE:
        print("plotly not installed — skipping 3D visualization.")
        return

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=initial_points[:, 0],
        y=initial_points[:, 1],
        z=initial_points[:, 2],
        mode="markers",
        marker=dict(size=2, color="red", opacity=0.3),
        name="Initial",
    ))

    fig.add_trace(go.Scatter3d(
        x=optimized_points[:, 0],
        y=optimized_points[:, 1],
        z=optimized_points[:, 2],
        mode="markers",
        marker=dict(size=2, color="blue", opacity=0.7),
        name="Optimized",
    ))

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
        ),
    )
    fig.show()
