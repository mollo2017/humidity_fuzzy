"""
Controlador Difuso Multivariable para un Extractor de Humedad.
Implementación comparativa de los tres modelos de inferencia difusa:
  1. Mamdani (Composición Max-Min + Defuzzificación Centroide / COG)
  2. Sugeno / TSK de Primer Orden (Consecuentes lineales + Promedio ponderado)
  3. Tsukamoto (Consecuentes monotónicos invertibles + Promedio ponderado)

Entradas:
  - Humedad Relativa (HR): [0, 100] % (4 valores lingüísticos)
  - Temperatura (T): [10, 40] °C (3 valores lingüísticos)
Salida:
  - Velocidad del Extractor (V): [0, 100] % de potencia
Base de reglas: Producto cartesiano completo (4 x 3 = 12 reglas).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. Funciones de membresía elementales
# =============================================================================

def trimf(x: np.ndarray | float, params: tuple[float, float, float]) -> np.ndarray:
    """Función de membresía triangular (a, b, c)."""
    a, b, c = params
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr, dtype=float)
    if b > a:
        mask_up = (x_arr > a) & (x_arr <= b)
        y[mask_up] = (x_arr[mask_up] - a) / (b - a)
    if c > b:
        mask_dn = (x_arr > b) & (x_arr < c)
        y[mask_dn] = (c - x_arr[mask_dn]) / (c - b)
    y[x_arr == b] = 1.0
    return y


def trapmf(x: np.ndarray | float, params: tuple[float, float, float, float]) -> np.ndarray:
    """Función de membresía trapezoidal (a, b, c, d)."""
    a, b, c, d = params
    x_arr = np.asarray(x, dtype=float)
    y = np.zeros_like(x_arr, dtype=float)
    if b > a:
        mask_up = (x_arr > a) & (x_arr < b)
        y[mask_up] = (x_arr[mask_up] - a) / (b - a)
    y[(x_arr >= b) & (x_arr <= c)] = 1.0
    if d > c:
        mask_dn = (x_arr > c) & (x_arr < d)
        y[mask_dn] = (d - x_arr[mask_dn]) / (d - c)
    return y


# =============================================================================
# 2. Definición de variables lingüísticas (Entradas compartidas)
# =============================================================================

HR_MFS: dict[str, Callable[[np.ndarray | float], np.ndarray]] = {
    "Baja": lambda x: trapmf(x, (0.0, 0.0, 25.0, 45.0)),
    "Normal": lambda x: trimf(x, (30.0, 50.0, 70.0)),
    "Alta": lambda x: trimf(x, (55.0, 75.0, 90.0)),
    "Muy Alta": lambda x: trapmf(x, (80.0, 90.0, 100.0, 100.0)),
}

TEMP_MFS: dict[str, Callable[[np.ndarray | float], np.ndarray]] = {
    "Fría": lambda x: trapmf(x, (10.0, 10.0, 16.0, 22.0)),
    "Templada": lambda x: trimf(x, (18.0, 24.0, 30.0)),
    "Caliente": lambda x: trapmf(x, (26.0, 32.0, 40.0, 40.0)),
}

# Universo discreto para la salida en Mamdani
V_UNIVERSE = np.linspace(0.0, 100.0, 1001)

# Consecuentes difusos para Mamdani
MAMDANI_CONSEQUENTS: dict[str, Callable[[np.ndarray | float], np.ndarray]] = {
    "Muy Baja": lambda v: trapmf(v, (0.0, 0.0, 10.0, 25.0)),
    "Baja": lambda v: trimf(v, (15.0, 30.0, 45.0)),
    "Media": lambda v: trimf(v, (35.0, 50.0, 65.0)),
    "Alta": lambda v: trimf(v, (55.0, 75.0, 90.0)),
    "Máxima": lambda v: trapmf(v, (80.0, 90.0, 100.0, 100.0)),
}

# Consecuentes lineales para Sugeno TSK de primer orden: z = p*HR + q*T + r
SUGENO_PARAMS: dict[str, tuple[float, float, float]] = {
    "Muy Baja": (0.15, 0.10, 2.0),
    "Baja": (0.25, 0.30, 8.0),
    "Media": (0.35, 0.50, 18.0),
    "Alta": (0.45, 0.60, 25.0),
    "Máxima": (0.50, 0.70, 28.0),
}

# Consecuentes monotónicos para Tsukamoto: (tipo, a, b)
#   - "dec": decreciente lineal de a -> b (mu=1 en a, mu=0 en b) -> z = b - w*(b - a)
#   - "inc": creciente lineal de a -> b (mu=0 en a, mu=1 en b) -> z = a + w*(b - a)
TSUKAMOTO_PARAMS: dict[str, tuple[str, float, float]] = {
    "Muy Baja": ("dec", 0.0, 25.0),
    "Baja": ("inc", 15.0, 40.0),
    "Media": ("inc", 35.0, 65.0),
    "Alta": ("inc", 55.0, 85.0),
    "Máxima": ("inc", 80.0, 100.0),
}


def tsukamoto_mf(v: np.ndarray, label: str) -> np.ndarray:
    """Evalúa la función de membresía monotónica de Tsukamoto."""
    kind, a, b = TSUKAMOTO_PARAMS[label]
    v_arr = np.asarray(v, dtype=float)
    if kind == "dec":
        return np.clip((b - v_arr) / (b - a), 0.0, 1.0)
    return np.clip((v_arr - a) / (b - a), 0.0, 1.0)


def tsukamoto_inverse(w: float, label: str) -> float:
    """Obtiene el valor certero z tal que mu_C(z) = w para Tsukamoto."""
    kind, a, b = TSUKAMOTO_PARAMS[label]
    if kind == "dec":
        return b - w * (b - a)
    return a + w * (b - a)


# =============================================================================
# 3. Base de reglas (Producto cartesiano completo: 4 x 3 = 12 reglas)
# =============================================================================

@dataclass(frozen=True)
class FuzzyRule:
    rule_id: int
    hr_label: str
    temp_label: str
    out_label: str


RULES: list[FuzzyRule] = [
    FuzzyRule(1, "Baja", "Fría", "Muy Baja"),
    FuzzyRule(2, "Baja", "Templada", "Muy Baja"),
    FuzzyRule(3, "Baja", "Caliente", "Baja"),
    FuzzyRule(4, "Normal", "Fría", "Baja"),
    FuzzyRule(5, "Normal", "Templada", "Media"),
    FuzzyRule(6, "Normal", "Caliente", "Media"),
    FuzzyRule(7, "Alta", "Fría", "Media"),
    FuzzyRule(8, "Alta", "Templada", "Alta"),
    FuzzyRule(9, "Alta", "Caliente", "Alta"),
    FuzzyRule(10, "Muy Alta", "Fría", "Alta"),
    FuzzyRule(11, "Muy Alta", "Templada", "Máxima"),
    FuzzyRule(12, "Muy Alta", "Caliente", "Máxima"),
]


# =============================================================================
# 4. Motores de inferencia: Mamdani, Sugeno y Tsukamoto
# =============================================================================

def fuzzify_inputs(hr: float, temp: float) -> tuple[dict[str, float], dict[str, float]]:
    """Calcula los grados de membresía de entrada para HR y Temperatura."""
    mu_hr = {label: float(fn(hr)) for label, fn in HR_MFS.items()}
    mu_temp = {label: float(fn(temp)) for label, fn in TEMP_MFS.items()}
    return mu_hr, mu_temp


def firing_strengths(
    mu_hr: dict[str, float], mu_temp: dict[str, float]
) -> list[tuple[FuzzyRule, float]]:
    """Calcula la fuerza de disparo w_i = min(mu_HR, mu_T) de las 12 reglas."""
    return [
        (rule, min(mu_hr[rule.hr_label], mu_temp[rule.temp_label]))
        for rule in RULES
    ]


def infer_mamdani(hr: float, temp: float) -> tuple[float, np.ndarray, list[tuple[FuzzyRule, float, np.ndarray]]]:
    """Inferencia Mamdani (Max-Min + Centroide)."""
    mu_hr, mu_temp = fuzzify_inputs(hr, temp)
    weights = firing_strengths(mu_hr, mu_temp)

    clipped_rules: list[tuple[FuzzyRule, float, np.ndarray]] = []
    aggregated = np.zeros_like(V_UNIVERSE)

    for rule, w in weights:
        mf_out = MAMDANI_CONSEQUENTS[rule.out_label](V_UNIVERSE)
        clipped = np.minimum(w, mf_out)
        clipped_rules.append((rule, w, clipped))
        aggregated = np.maximum(aggregated, clipped)

    area = float(np.trapezoid(aggregated, V_UNIVERSE))
    if area == 0.0:
        return 0.0, aggregated, clipped_rules
    cog = float(np.trapezoid(V_UNIVERSE * aggregated, V_UNIVERSE) / area)
    return cog, aggregated, clipped_rules


def infer_sugeno(hr: float, temp: float) -> tuple[float, list[tuple[FuzzyRule, float, float]]]:
    """Inferencia Sugeno (TSK de primer orden + promedio ponderado)."""
    mu_hr, mu_temp = fuzzify_inputs(hr, temp)
    weights = firing_strengths(mu_hr, mu_temp)

    rule_outputs: list[tuple[FuzzyRule, float, float]] = []
    num = 0.0
    den = 0.0
    for rule, w in weights:
        p, q, r = SUGENO_PARAMS[rule.out_label]
        z_i = float(np.clip(p * hr + q * temp + r, 0.0, 100.0))
        rule_outputs.append((rule, w, z_i))
        num += w * z_i
        den += w

    v_out = num / den if den > 0.0 else 0.0
    return v_out, rule_outputs


def infer_tsukamoto(hr: float, temp: float) -> tuple[float, list[tuple[FuzzyRule, float, float]]]:
    """Inferencia Tsukamoto (consecuentes monotónicos + promedio ponderado)."""
    mu_hr, mu_temp = fuzzify_inputs(hr, temp)
    weights = firing_strengths(mu_hr, mu_temp)

    rule_outputs: list[tuple[FuzzyRule, float, float]] = []
    num = 0.0
    den = 0.0
    for rule, w in weights:
        if w > 0.0:
            z_i = tsukamoto_inverse(w, rule.out_label)
            num += w * z_i
            den += w
        else:
            z_i = float("nan")
        rule_outputs.append((rule, w, z_i))

    v_out = num / den if den > 0.0 else 0.0
    return v_out, rule_outputs


# =============================================================================
# 5. Generación de gráficas
# =============================================================================

def generate_plots(out_dir: str, hr_ex: float = 65.0, temp_ex: float = 28.0) -> None:
    """Genera las 5 gráficas comparativas del sistema difuso."""
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

    # --- Gráfica 1: Funciones de membresía de entrada ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    hr_grid = np.linspace(0, 100, 500)
    for label, fn in HR_MFS.items():
        axes[0].plot(hr_grid, fn(hr_grid), linewidth=2, label=label)
    axes[0].axvline(hr_ex, color="k", linestyle="--", alpha=0.6, label=f"Ejemplo HR={hr_ex}%")
    axes[0].set_title("Entrada 1: Humedad Relativa (HR)")
    axes[0].set_xlabel("Humedad Relativa (%)")
    axes[0].set_ylabel("Grado de membresía (μ)")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    t_grid = np.linspace(10, 40, 500)
    for label, fn in TEMP_MFS.items():
        axes[1].plot(t_grid, fn(t_grid), linewidth=2, label=label)
    axes[1].axvline(temp_ex, color="k", linestyle="--", alpha=0.6, label=f"Ejemplo T={temp_ex}°C")
    axes[1].set_title("Entrada 2: Temperatura (T)")
    axes[1].set_xlabel("Temperatura (°C)")
    axes[1].set_ylabel("Grado de membresía (μ)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_funciones_membresia_entradas.png"))
    plt.close(fig)

    # --- Gráfica 2: Consecuentes Mamdani vs Tsukamoto ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, fn in MAMDANI_CONSEQUENTS.items():
        axes[0].plot(V_UNIVERSE, fn(V_UNIVERSE), linewidth=2, label=label)
    axes[0].set_title("Consecuentes Mamdani (Conjuntos Difusos)")
    axes[0].set_xlabel("Velocidad del Extractor (%)")
    axes[0].set_ylabel("Grado de membresía (μ)")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    for label in TSUKAMOTO_PARAMS:
        axes[1].plot(V_UNIVERSE, tsukamoto_mf(V_UNIVERSE, label), linewidth=2, label=label)
    axes[1].set_title("Consecuentes Tsukamoto (Funciones Monotónicas)")
    axes[1].set_xlabel("Velocidad del Extractor (%)")
    axes[1].set_ylabel("Grado de membresía (μ)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "02_consecuentes_tres_modelos.png"))
    plt.close(fig)

    # --- Gráfica 3: Agregación Mamdani para el ejemplo demostrativo ---
    v_mam, agg, clipped = infer_mamdani(hr_ex, temp_ex)
    v_sug, _ = infer_sugeno(hr_ex, temp_ex)
    v_tsu, _ = infer_tsukamoto(hr_ex, temp_ex)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for rule, w, clip in clipped:
        if w > 0:
            ax.plot(
                V_UNIVERSE,
                clip,
                linestyle="--",
                linewidth=1.3,
                label=f"R{rule.rule_id} ({rule.out_label}, w={w:.3f})",
            )
    ax.fill_between(V_UNIVERSE, 0, agg, color="steelblue", alpha=0.35, label="Salida agregada (Max)")
    ax.plot(V_UNIVERSE, agg, color="navy", linewidth=2)
    ax.axvline(v_mam, color="crimson", linewidth=2, label=f"Mamdani COG = {v_mam:.2f}%")
    ax.axvline(v_sug, color="darkorange", linestyle="-.", linewidth=1.8, label=f"Sugeno = {v_sug:.2f}%")
    ax.axvline(v_tsu, color="seagreen", linestyle=":", linewidth=2, label=f"Tsukamoto = {v_tsu:.2f}%")
    ax.set_title(f"Inferencia y Defuzzificación para HR = {hr_ex}%, T = {temp_ex}°C")
    ax.set_xlabel("Velocidad del Extractor (%)")
    ax.set_ylabel("Grado de membresía (μ)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "03_ejemplo_mamdani_agregacion.png"))
    plt.close(fig)

    # --- Gráfica 4: Superficies de control 3D ---
    hr_s = np.linspace(0, 100, 35)
    t_s = np.linspace(10, 40, 35)
    HR_M, T_M = np.meshgrid(hr_s, t_s)
    Z_mam = np.zeros_like(HR_M)
    Z_sug = np.zeros_like(HR_M)
    Z_tsu = np.zeros_like(HR_M)

    for i in range(HR_M.shape[0]):
        for j in range(HR_M.shape[1]):
            h_val, t_val = float(HR_M[i, j]), float(T_M[i, j])
            Z_mam[i, j] = infer_mamdani(h_val, t_val)[0]
            Z_sug[i, j] = infer_sugeno(h_val, t_val)[0]
            Z_tsu[i, j] = infer_tsukamoto(h_val, t_val)[0]

    fig = plt.figure(figsize=(14, 4.3))
    titles = ["Superficie Mamdani", "Superficie Sugeno (TSK)", "Superficie Tsukamoto"]
    for idx, (Z, title) in enumerate(zip([Z_mam, Z_sug, Z_tsu], titles), start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        surf = ax.plot_surface(HR_M, T_M, Z, cmap="viridis", edgecolor="none", alpha=0.9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("HR (%)", fontsize=8)
        ax.set_ylabel("Temp (°C)", fontsize=8)
        ax.set_zlabel("Velocidad (%)", fontsize=8)
        ax.set_zlim(0, 100)
        ax.view_init(elev=25, azim=-130)
        fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.1)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "04_superficies_control_3d.png"))
    plt.close(fig)

    # --- Gráfica 5: Comparación por escenarios ---
    scenarios = [
        ("Frío y seco\n(20%, 14°C)", 20.0, 14.0),
        ("Confort\n(45%, 23°C)", 45.0, 23.0),
        ("Ejemplo\n(65%, 28°C)", 65.0, 28.0),
        ("Húmedo frío\n(82%, 17°C)", 82.0, 17.0),
        ("Bochornoso\n(78%, 31°C)", 78.0, 31.0),
        ("Crítico\n(94%, 35°C)", 94.0, 35.0),
    ]
    labels = [s[0] for s in scenarios]
    y_mam = [infer_mamdani(h, t)[0] for _, h, t in scenarios]
    y_sug = [infer_sugeno(h, t)[0] for _, h, t in scenarios]
    y_tsu = [infer_tsukamoto(h, t)[0] for _, h, t in scenarios]

    x_pos = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    b1 = ax.bar(x_pos - width, y_mam, width, label="Mamdani", color="steelblue")
    b2 = ax.bar(x_pos, y_sug, width, label="Sugeno (TSK)", color="darkorange")
    b3 = ax.bar(x_pos + width, y_tsu, width, label="Tsukamoto", color="seagreen")

    for bars in (b1, b2, b3):
        for bar in bars:
            h_val = bar.get_height()
            ax.annotate(
                f"{h_val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h_val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_title("Comparación de Velocidad del Extractor por Escenario")
    ax.set_ylabel("Velocidad del Extractor (%)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "05_comparacion_escenarios.png"))
    plt.close(fig)


# =============================================================================
# 6. Ejecución principal y reporte en consola
# =============================================================================

def main() -> None:
    hr_ex, temp_ex = 65.0, 28.0

    print("=" * 74)
    print("CONTROLADOR DIFUSO MULTIVARIABLE - EXTRACTOR DE HUMEDAD (12 REGLAS)")
    print("=" * 74)
    print(f"\n>>> EJEMPLO DEMOSTRATIVO: HR = {hr_ex} %, Temperatura = {temp_ex} °C\n")

    mu_hr, mu_temp = fuzzify_inputs(hr_ex, temp_ex)
    print("1. Fuzzificación de entradas:")
    print("   Humedad Relativa:", {k: round(v, 4) for k, v in mu_hr.items()})
    print("   Temperatura:     ", {k: round(v, 4) for k, v in mu_temp.items()})

    v_mam, _, _ = infer_mamdani(hr_ex, temp_ex)
    v_sug, sug_rules = infer_sugeno(hr_ex, temp_ex)
    v_tsu, tsu_rules = infer_tsukamoto(hr_ex, temp_ex)

    print("\n2. Evaluación de las 12 reglas (activas con w_i > 0):")
    print(f"   {'Regla':<6} {'Antecedente':<28} {'Consec.':<10} {'w_i':<8} {'z_Sugeno':<10} {'z_Tsukamoto'}")
    print("   " + "-" * 72)
    for (rule, w_s, z_s), (_, _, z_t) in zip(sug_rules, tsu_rules):
        if w_s > 0.0:
            ant = f"{rule.hr_label} AND {rule.temp_label}"
            print(f"   R{rule.rule_id:<5} {ant:<28} {rule.out_label:<10} {w_s:<8.4f} {z_s:<10.4f} {z_t:.4f}")

    print("\n3. Salidas finales para el ejemplo demostrativo:")
    print(f"   - Mamdani (COG):  {v_mam:.4f} %")
    print(f"   - Sugeno (TSK):   {v_sug:.4f} %")
    print(f"   - Tsukamoto:      {v_tsu:.4f} %")

    scenarios = [
        ("Frío y seco", 20.0, 14.0),
        ("Confort estándar", 45.0, 23.0),
        ("Ejemplo demostrativo", 65.0, 28.0),
        ("Húmedo y frío", 82.0, 17.0),
        ("Bochornoso", 78.0, 31.0),
        ("Crítico extremo", 94.0, 35.0),
    ]

    print("\n" + "=" * 74)
    print("TABLA COMPARATIVA MULTI-ESCENARIO")
    print("=" * 74)
    header = (
        f"{'Escenario':<21} {'HR(%)':>6} {'T(°C)':>6} "
        f"{'Mamdani':>9} {'Sugeno':>9} {'Tsukam.':>9} "
        f"{'|M-S|':>7} {'|M-T|':>7} {'|S-T|':>7}"
    )
    print(header)
    print("-" * len(header))
    for name, h, t in scenarios:
        vm = infer_mamdani(h, t)[0]
        vs = infer_sugeno(h, t)[0]
        vt = infer_tsukamoto(h, t)[0]
        print(
            f"{name:<21} {h:6.1f} {t:6.1f} "
            f"{vm:9.2f} {vs:9.2f} {vt:9.2f} "
            f"{abs(vm - vs):7.2f} {abs(vm - vt):7.2f} {abs(vs - vt):7.2f}"
        )

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graficas")
    generate_plots(out_dir, hr_ex, temp_ex)
    print(f"\nGráficas generadas exitosamente en: {out_dir}")


if __name__ == "__main__":
    main()
