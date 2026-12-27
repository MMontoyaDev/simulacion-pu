"""
Simulador Físico-Químico 0D de Crecimiento de Espuma Flexible de Poliuretano
============================================================================
Modelo de primeros principios (balances de materia en equivalentes funcionales,
cinética acoplada Gel/Blow en fase condensada, expansión de CO2 y balance de
energía en potencia total con área mojada dinámica).

Modelo parametrizado para reactor discontinuo cúbico abierto (L = 25 cm,
h_final ≈ 24 cm en ~128 s) y preparado para exportar telemetría a 30 fps en
formato JSON para motores de renderizado 3D (Three.js / React Three Fiber / PyVista).

Dependencias:
    pip install numpy scipy matplotlib pandas
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


# =============================================================================
# 1. CONFIGURACIÓN DEL MODELO Y CONSTANTES FÍSICAS
# =============================================================================

R_ENERGIA = 8.314   # J / (mol * K)        -> Exclusiva para Arrhenius y termodinámica
R_GAS = 82.057      # (cm^3 * atm)/(mol*K) -> Exclusiva para Ley de Gases Ideales


@dataclass
class ParametrosSimulacion:
    # Geometría del recipiente cúbico abierto por la cara superior
    L_cm: float = 25.0                 # Arista del cubo (cm). Referencia: 25 cm
    escalar_masa_a_geometria: bool = True  # Si L_cm != 25, escala masas por (L_cm/25)^3

    # Condiciones ambientales y transferencia de calor
    T_amb_K: float = 295.9             # Temperatura inicial y ambiente (K) -> 22.75 °C
    P_atm: float = 0.933629            # Presión atmosférica local (atm)
    U_W_m2K: float = 2.15              # Coeficiente global de convección (Churchill-Chu)

    # Formulación base de referencia para L = 25 cm (masas en gramos)
    m_poliol_g: float = 340.0
    m_h2o_g: float = 11.689
    m_silicona_g: float = 4.760
    m_amina_g: float = 0.340
    m_sn_g: float = 0.622
    m_tdi_g: float = 152.16

    # Propiedades químicas y físicas
    OH_number: float = 47.0            # mg KOH / g poliol
    PM_H2O: float = 18.015             # g / mol
    PM_TDI: float = 174.16             # g / mol (funcionalidad = 2 NCO/mol)
    PM_CO2: float = 44.01              # g / mol
    PM_SN: float = 405.12              # g / mol (octoato de estaño)
    PM_AMINA: float = 112.17           # g / mol (catalizador amínico)

    # Cinética de 2.º orden global en fase condensada
    # Unidades de A: cm^6 / (mol^2 * s) al incluir la concentración molar del catalizador
    A_gel: float = 7.153e12            # Factor pre-exponencial reacción de gel (OH + NCO)
    Ea_gel_J_mol: float = 42000.0      # Energía de activación reacción de gel (J/mol)
    A_blow: float = 1.724e11           # Factor pre-exponencial reacción de soplado (H2O + NCO)
    Ea_blow_J_mol: float = 33869.1     # Energía de activación reacción de soplado (J/mol)

    # Entalpías calorimétricas de reacción (-DeltaH > 0 por ser exotérmicas)
    dH_gel_J_eq: float = 85000.0       # J liberados por equivalente de enlace uretano
    dH_blow_J_mol: float = 140000.0    # J liberados por mol de H2O reaccionado (urea + CO2)

    # Parámetros de nucleación y retención de gas CO2
    eta_gas: float = 0.6448            # Fracción de CO2 retenido que contribuye a la expansión
    n_co2_dis_ref_mol: float = 0.0050  # Moles de CO2 disuelto antes de nuclear (a escala L=25 cm)

    # Parámetro reológico fenomenológico para visualización 3D (transición líquido -> sólido)
    k_viscosidad: float = 8.0          # mu*(t) = exp(k_viscosidad * X_OH)

    # Ventana temporal y muestreo para renderizado 3D
    t_fin_s: float = 180.0             # Duración de simulación (s)
    fps: int = 30                      # Cuadros por segundo para exportación JSON


# =============================================================================
# 2. MOTOR FÍSICO-QUÍMICO (SOLVER DE EDOs)
# =============================================================================

def calcular_propiedades_base(cfg: ParametrosSimulacion) -> Dict[str, float]:
    """Calcula masas escaladas, equivalentes funcionales iniciales, V_L0 y C_th0."""
    factor_escala = (cfg.L_cm / 25.0) ** 3 if cfg.escalar_masa_a_geometria else 1.0

    m_pol = cfg.m_poliol_g * factor_escala
    m_h2o = cfg.m_h2o_g * factor_escala
    m_sil = cfg.m_silicona_g * factor_escala
    m_amina = cfg.m_amina_g * factor_escala
    m_sn = cfg.m_sn_g * factor_escala
    m_tdi = cfg.m_tdi_g * factor_escala
    m_total = m_pol + m_h2o + m_sil + m_amina + m_sn + m_tdi

    # Equivalentes funcionales iniciales (evita mezcla de moles moleculares y funcionalidad)
    N_OH_0 = (cfg.OH_number * m_pol) / 56100.0
    N_H2O_0 = m_h2o / cfg.PM_H2O
    N_NCO_0 = 2.0 * (m_tdi / cfg.PM_TDI)

    # Moles de catalizadores
    n_sn = m_sn / cfg.PM_SN
    n_amina = m_amina / cfg.PM_AMINA

    # Volumen líquido inicial (cm^3) y densidad media de fase condensada (g/cm^3)
    V_L0 = (
        m_pol / 1.020
        + m_h2o / 0.998
        + m_sil / 1.030
        + m_amina / 0.929
        + m_sn / 1.250
        + m_tdi / 1.220
    )
    rho_L = m_total / V_L0

    # Capacidad calorífica másica total inicial (J/K)
    # (Se usan calores específicos másicos en J/(g*K) para evitar distorsión por PM del polímero)
    C_th_0 = (
        m_pol * (6012.5 / 3250.0)
        + m_h2o * (75.24 / 18.0)
        + m_sil * 1.80
        + m_amina * (207.5145 / 112.17)
        + m_sn * (607.68 / 405.12)
        + m_tdi * (287.800002 / 174.0)
    )

    n_co2_dis = cfg.n_co2_dis_ref_mol * factor_escala

    return {
        "factor_escala": factor_escala,
        "m_total_g": m_total,
        "N_OH_0": N_OH_0,
        "N_H2O_0": N_H2O_0,
        "N_NCO_0": N_NCO_0,
        "n_sn": n_sn,
        "n_amina": n_amina,
        "V_L0_cm3": V_L0,
        "rho_L_g_cm3": rho_L,
        "C_th_0_J_K": C_th_0,
        "n_co2_dis_mol": n_co2_dis,
    }


def simular_espuma(cfg: ParametrosSimulacion) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Integra el sistema acoplado [X_OH, X_H2O, T] y devuelve la serie temporal completa."""
    base = calcular_propiedades_base(cfg)
    L_cm = cfg.L_cm
    L_m = L_cm / 100.0
    area_base_cm2 = L_cm ** 2

    def sistema_edos(t: float, y: np.ndarray) -> list[float]:
        X_OH, X_H2O, T = y
        X_OH_c = float(np.clip(X_OH, 0.0, 1.0))
        X_H2O_c = float(np.clip(X_H2O, 0.0, 1.0))

        # 1. Estequiometría exacta en equivalentes funcionales
        N_NCO = max(
            base["N_NCO_0"] - base["N_OH_0"] * X_OH_c - 2.0 * base["N_H2O_0"] * X_H2O_c,
            0.0,
        )

        # 2. Volumen de la fase condensada (donde ocurre la cinética química)
        n_co2_gen = base["N_H2O_0"] * X_H2O_c
        m_cond = base["m_total_g"] - cfg.PM_CO2 * n_co2_gen
        V_L = m_cond / base["rho_L_g_cm3"]

        # 3. Concentraciones efectivas en fase condensada (mol/cm^3)
        C_NCO = N_NCO / V_L
        C_sn = base["n_sn"] / V_L
        C_amina = base["n_amina"] / V_L

        # 4. Constantes cinéticas con Arrhenius (R_ENERGIA = 8.314)
        k1 = cfg.A_gel * C_sn * np.exp(-cfg.Ea_gel_J_mol / (R_ENERGIA * T))
        k2 = cfg.A_blow * C_amina * np.exp(-cfg.Ea_blow_J_mol / (R_ENERGIA * T))

        # 5. Velocidades de conversión (2.º orden global)
        dX_OH_dt = k1 * C_NCO * (1.0 - X_OH_c)
        dX_H2O_dt = k2 * C_NCO * (1.0 - X_H2O_c)

        # 6. Expansión de gas y área mojada dinámica del recipiente metálico
        n_co2_libre = max(0.0, cfg.eta_gas * (n_co2_gen - base["n_co2_dis_mol"]))
        V_co2 = (n_co2_libre * R_GAS * T) / cfg.P_atm
        V_espuma = V_L + V_co2
        h_m = (V_espuma / area_base_cm2) / 100.0

        # Base + 4 paredes mojadas (limitadas por altura del cubo L) + cara superior libre
        A_s_dinamica = (L_m ** 2) + 4.0 * L_m * min(h_m, L_m) + (L_m ** 2)

        # 7. Balance de energía en potencia total (Watts = J/s)
        n_co2_escapado = max(0.0, n_co2_gen - n_co2_libre)
        C_th = base["C_th_0_J_K"] - n_co2_escapado * 37.224

        Q_generado = (
            cfg.dH_gel_J_eq * base["N_OH_0"] * dX_OH_dt
            + cfg.dH_blow_J_mol * base["N_H2O_0"] * dX_H2O_dt
        )
        Q_perdido = cfg.U_W_m2K * A_s_dinamica * (T - cfg.T_amb_K)

        dT_dt = (Q_generado - Q_perdido) / C_th
        return [dX_OH_dt, dX_H2O_dt, dT_dt]

    n_frames = int(cfg.t_fin_s * cfg.fps) + 1
    t_eval = np.linspace(0.0, cfg.t_fin_s, n_frames)

    sol = solve_ivp(
        sistema_edos,
        t_span=(0.0, cfg.t_fin_s),
        y0=[0.0, 0.0, cfg.T_amb_K],
        method="Radau",
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"Error en el integrador numérico: {sol.message}")

    X_OH, X_H2O, T_K = sol.y
    N_NCO = base["N_NCO_0"] - base["N_OH_0"] * X_OH - 2.0 * base["N_H2O_0"] * X_H2O
    n_co2_gen = base["N_H2O_0"] * X_H2O
    m_cond = base["m_total_g"] - cfg.PM_CO2 * n_co2_gen
    V_L = m_cond / base["rho_L_g_cm3"]

    n_co2_libre = np.maximum(0.0, cfg.eta_gas * (n_co2_gen - base["n_co2_dis_mol"]))
    V_co2 = (n_co2_libre * R_GAS * T_K) / cfg.P_atm
    V_espuma_gas = V_L + V_co2

    # Tras el curado estructural (celda abierta), la red polimérica fija la altura
    # y evita contracción térmica artificial al enfriarse el CO2 (entra aire ambiente).
    V_espuma = np.maximum.accumulate(V_espuma_gas)
    h_cm = V_espuma / area_base_cm2
    porosidad = np.clip((V_espuma - V_L) / V_espuma, 0.0, 0.999)

    # Densidad aparente (kg/m^3): masa condensada + gas atrapado sobre volumen de espuma
    m_espuma_g = m_cond + cfg.PM_CO2 * n_co2_libre
    densidad_kg_m3 = (m_espuma_g / V_espuma) * 1000.0

    # Indicadores auxiliares para shaders / deformación 3D
    visc_norm = np.expm1(cfg.k_viscosidad * X_OH) / np.expm1(cfg.k_viscosidad)  # [0, 1]
    rugosidad_3d = 0.12 + 0.78 * porosidad  # De líquido brillante (0.12) a espuma mate (0.90)

    df = pd.DataFrame(
        {
            "t_s": sol.t,
            "X_OH": X_OH,
            "X_H2O": X_H2O,
            "N_NCO_eq": N_NCO,
            "T_K": T_K,
            "T_C": T_K - 273.15,
            "V_L_cm3": V_L,
            "V_espuma_cm3": V_espuma,
            "h_cm": h_cm,
            "porosidad": porosidad,
            "densidad_kg_m3": densidad_kg_m3,
            "viscosidad_norm": visc_norm,
            "rugosidad_3d": rugosidad_3d,
        }
    )
    return df, base


# =============================================================================
# 3. VALIDACIÓN FÍSICA AUTOMATIZADA
# =============================================================================

def validar_resultados(df: pd.DataFrame, cfg: ParametrosSimulacion) -> Dict[str, bool]:
    """Ejecuta los criterios de validación física antes de pasar datos al motor 3D."""
    T_pico = float(df["T_K"].max())
    h_final = float(df["h_cm"].iloc[-1])
    rho_final = float(df["densidad_kg_m3"].iloc[-1])

    # Rango de altura esperada escalada proporcionalmente a L_cm (en L=25 -> 20-26 cm)
    factor_L = cfg.L_cm / 25.0 if cfg.escalar_masa_a_geometria else 1.0
    h_min, h_max = 19.0 * factor_L, 26.5 * factor_L

    # Umbrales de validación física para el caso base L = 25 cm
    es_caso_base = abs(cfg.L_cm - 25.0) < 1e-6
    t_min, t_max = (375.0, 425.0) if es_caso_base else (360.0, 430.0)
    rho_min, rho_max = (28.0, 40.0) if es_caso_base else (28.0, 42.0)

    checks = {
        "conversiones_en_rango_[0,1]": bool(
            (df["X_OH"].between(-1e-6, 1.0001).all())
            and (df["X_H2O"].between(-1e-6, 1.0001).all())
        ),
        "exceso_NCO_positivo": bool((df["N_NCO_eq"] > 0.0).all()),
        f"pico_termico_realista_({int(t_min)}K-{int(t_max)}K)": bool(t_min <= T_pico <= t_max),
        "altura_coherente_con_geometria": bool(h_min <= h_final <= h_max),
        f"densidad_final_realista_({int(rho_min)}-{int(rho_max)}_kg_m3)": bool(
            rho_min <= rho_final <= rho_max
        ),
    }
    return checks


# =============================================================================
# 4. EXPORTACIÓN DE TELEMETRÍA (JSON 3D + CSV) Y VISUALIZACIÓN
# =============================================================================

def exportar_datos(
    df: pd.DataFrame,
    cfg: ParametrosSimulacion,
    checks: Dict[str, bool],
    out_dir: Path,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"resultados_espuma_L{int(cfg.L_cm)}cm.csv"
    json_path = out_dir / f"telemetria_espuma_3d_L{int(cfg.L_cm)}cm.json"

    df.to_csv(csv_path, index=False, float_format="%.6f")

    payload = {
        "metadata": {
            "descripcion": "Telemetría 0D de crecimiento de espuma flexible de poliuretano",
            "parametros": asdict(cfg),
            "validacion_fisica": checks,
            "resumen": {
                "h_inicial_cm": round(float(df["h_cm"].iloc[0]), 3),
                "h_final_cm": round(float(df["h_cm"].iloc[-1]), 3),
                "T_inicial_C": round(float(df["T_C"].iloc[0]), 2),
                "T_pico_C": round(float(df["T_C"].max()), 2),
                "t_T_pico_s": round(float(df.loc[df["T_C"].idxmax(), "t_s"]), 2),
                "densidad_final_kg_m3": round(float(df["densidad_kg_m3"].iloc[-1]), 2),
                "porosidad_final": round(float(df["porosidad"].iloc[-1]), 4),
            },
        },
        "frames": [
            {
                "t": round(float(r.t_s), 3),
                "h_cm": round(float(r.h_cm), 4),
                "V_cm3": round(float(r.V_espuma_cm3), 2),
                "T_K": round(float(r.T_K), 2),
                "T_C": round(float(r.T_C), 2),
                "X_OH": round(float(r.X_OH), 4),
                "X_H2O": round(float(r.X_H2O), 4),
                "porosidad": round(float(r.porosidad), 4),
                "densidad_kg_m3": round(float(r.densidad_kg_m3), 2),
                "viscosidad_norm": round(float(r.viscosidad_norm), 4),
                "rugosidad_3d": round(float(r.rugosidad_3d), 4),
            }
            for r in df.itertuples(index=False)
        ],
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    return csv_path, json_path


def graficar_diagnostico(df: pd.DataFrame, cfg: ParametrosSimulacion, out_dir: Path, mostrar: bool) -> Path:
    import matplotlib.pyplot as plt

    # Curva de referencia (cubo L = 25 cm)
    t_exp = np.array([0, 5, 10, 14, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 128], dtype=float)
    h_exp = np.array([0.76, 0.8, 0.8, 0.9, 2.4, 4.2, 6.9, 8.0, 10.6, 14.0, 16.1, 18.3, 20.1, 21.8, 23.4, 24.0])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    fig.suptitle(
        f"Simulación de Crecimiento de Espuma de Poliuretano (Cubo L = {cfg.L_cm:.0f} cm)",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Altura h(t)
    ax = axes[0, 0]
    ax.plot(df["t_s"], df["h_cm"], color="#1f77b4", lw=2.2, label="h(t) Simulada")
    if abs(cfg.L_cm - 25.0) < 1e-6:
        ax.scatter(t_exp, h_exp, color="#d62728", s=28, zorder=5, label="Curva de referencia (Ref.)")
    ax.set_ylabel("Altura (cm)")
    ax.set_title("Perfil de Crecimiento Vertical")
    ax.grid(True, alpha=0.35)
    ax.legend()

    # 2. Temperatura T(t)
    ax = axes[0, 1]
    ax.plot(df["t_s"], df["T_C"], color="#d62728", lw=2.2, label="T núcleo (°C)")
    ax.axhline(cfg.T_amb_K - 273.15, color="gray", ls="--", lw=1, label="T ambiente")
    ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Perfil Térmico Exotérmico")
    ax.grid(True, alpha=0.35)
    ax.legend()

    # 3. Conversiones químicas
    ax = axes[1, 0]
    ax.plot(df["t_s"], df["X_OH"], color="#2ca02c", lw=2.2, label="X_OH (Gelificación)")
    ax.plot(df["t_s"], df["X_H2O"], color="#ff7f0e", lw=2.2, ls="--", label="X_H2O (Soplado)")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Conversión (adimensional)")
    ax.set_title("Cinética Competitiva: Gel vs. Blow")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.35)
    ax.legend()

    # 4. Densidad y Porosidad
    ax = axes[1, 1]
    ax.plot(df["t_s"], df["densidad_kg_m3"], color="#9467bd", lw=2.2, label="Densidad (kg/m³)")
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Densidad aparente (kg/m³)", color="#9467bd")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.35)
    ax2 = ax.twinx()
    ax2.plot(df["t_s"], df["porosidad"] * 100.0, color="#17becf", lw=1.8, ls=":", label="Porosidad (%)")
    ax2.set_ylabel("Porosidad (%)", color="#17becf")
    ax.set_title("Evolución de Densidad y Porosidad")

    plt.tight_layout()
    fig_path = out_dir / f"diagnostico_espuma_L{int(cfg.L_cm)}cm.png"
    plt.savefig(fig_path, dpi=150)
    if mostrar:
        plt.show()
    else:
        plt.close(fig)
    return fig_path


# =============================================================================
# 5. PUNTO DE ENTRADA CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Simulador 0D de espuma de poliuretano para renderizado 3D.")
    parser.add_argument("--arista", type=float, default=25.0, help="Arista del cubo en cm (default: 25.0; usar 5.0 para escala mini)")
    parser.add_argument("--t-fin", type=float, default=180.0, help="Tiempo total de simulación en segundos (default: 180.0)")
    parser.add_argument("--fps", type=int, default=30, help="Frames por segundo para el JSON 3D (default: 30)")
    parser.add_argument("--salida", type=str, default="salida_simulacion", help="Carpeta de salida para CSV/JSON/PNG")
    parser.add_argument("--no-plot", action="store_true", help="Ejecutar sin abrir ventana de Matplotlib (modo headless)")
    args = parser.parse_args()

    cfg = ParametrosSimulacion(L_cm=args.arista, t_fin_s=args.t_fin, fps=args.fps)
    df, _ = simular_espuma(cfg)
    checks = validar_resultados(df, cfg)

    out_dir = Path(args.salida)
    csv_path, json_path = exportar_datos(df, cfg, checks, out_dir)
    fig_path = graficar_diagnostico(df, cfg, out_dir, mostrar=not args.no_plot)

    print("=" * 68)
    print(f"SIMULACIÓN COMPLETADA | Cubo L = {cfg.L_cm:.1f} cm | Frames: {len(df)}")
    print("-" * 68)
    print(f"Altura inicial / final : {df['h_cm'].iloc[0]:.2f} cm -> {df['h_cm'].iloc[-1]:.2f} cm")
    print(f"Temperatura inicial    : {df['T_C'].iloc[0]:.2f} °C")
    print(f"Temperatura pico       : {df['T_C'].max():.2f} °C (en t = {df.loc[df['T_C'].idxmax(), 't_s']:.1f} s)")
    print(f"Conversión final       : X_OH = {df['X_OH'].iloc[-1]:.4f} | X_H2O = {df['X_H2O'].iloc[-1]:.4f}")
    print(f"Densidad aparente final: {df['densidad_kg_m3'].iloc[-1]:.2f} kg/m³")
    print(f"Porosidad final        : {df['porosidad'].iloc[-1]*100:.2f} %")
    print("-" * 68)
    print("Validación física automatizada:")
    for nombre, ok in checks.items():
        print(f"  [{'OK' if ok else 'FALLO'}] {nombre}")
    print("-" * 68)
    print(f"CSV  exportado : {csv_path}")
    print(f"JSON exportado : {json_path}")
    print(f"PNG  exportado : {fig_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
