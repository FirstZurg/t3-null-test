"""
T3 Null Test Simulation (Model B).

Computes the current-suppression factor K(Δφ) = I_on / I_off
for the frame-compensation channel (Channel III) in the
rotated-frame geometrodynamics model.

Formula (13):
    K(Δφ) = 1 / sqrt(Δφ² + δφ_err² + (ΔA/A)² + ε_match²)

Default parameters:
    δφ_err = ΔA/A = ε_match = 1e-3

Output:
    K(0)   = 577.4  (55.2 dB)
    FWHM   = 6.00 mrad
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# Параметры модели (Модель B, формула 13)
# ============================================================
DELTA_PHI_ERR = 1e-3   # δφ_err — аппаратная погрешность синтезатора
DELTA_A       = 1e-3   # ΔA/A — амплитудная расстройка
EPS_MATCH     = 1e-3   # ε_match = |1 - κ_EM φ_0 / (c A_ind)|

# Пиковое подавление при Δφ = 0:
K_MAX = 1.0 / np.sqrt(DELTA_PHI_ERR**2 + DELTA_A**2 + EPS_MATCH**2)
# = 577.4 (55.2 дБ)

# Полная ширина пика на полувысоте:
FWHM = 2.0 * np.sqrt(3.0) * np.sqrt(
    DELTA_PHI_ERR**2 + DELTA_A**2 + EPS_MATCH**2
)
# = 6.00 мрад


# ============================================================
# 1. Сигнал канала H5: K(Δφ) — лоренцевский пик
# ============================================================
def K_signal(dphi, dphi_err=DELTA_PHI_ERR, delta_A=DELTA_A, eps_match=EPS_MATCH):
    """
    Коэффициент подавления тока K = I_on / I_off.

    Параметры
    ----------
    dphi : float или np.ndarray
        Управляемая фазовая расстройка (рад).
    dphi_err : float
        Аппаратная погрешность синтезатора (рад).
    delta_A : float
        Амплитудная расстройка ΔA/A.
    eps_match : float
        Рассогласование реперной связи ε_match.

    Возвращает
    ----------
    K : float или np.ndarray
        Коэффициент подавления.
    """
    denom = np.sqrt(dphi**2 + dphi_err**2 + delta_A**2 + eps_match**2)
    return 1.0 / denom


# ============================================================
# 2. Нормированный остаточный ток I_off/I_on = 1/K
# ============================================================
def I_off_norm(dphi, **kwargs):
    """Нормированный остаточный ток: провал при Δφ = 0."""
    return 1.0 / K_signal(dphi, **kwargs)


# ============================================================
# 3. Паразитная EM-наводка: гладкий отклик без пика
# ============================================================
def K_crosstalk(dphi, amp=0.05, width=0.5):
    """Гладкая модель паразитной наводки (без резонансного пика)."""
    return 1.0 / np.sqrt(1.0 + (amp * np.sin(dphi / width))**2)


# ============================================================
# 4. График: K(Δφ) и I_off/I_on
# ============================================================
def plot_comparison(filename="T3_K_vs_dphi.png"):
    dphi = np.linspace(-5e-3, 5e-3, 2001)

    K_sig = K_signal(dphi)
    K_xt  = K_crosstalk(dphi)
    I_off = I_off_norm(dphi)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)

    # --- Левая панель: K(Δφ) — пик ---
    ax1.plot(dphi * 1e3, K_sig, 'b-', lw=2, label='Канал H5: $K(\\Delta\\varphi)$')
    ax1.plot(dphi * 1e3, K_xt,  'r--', lw=1.5, label='Паразитная наводка')
    ax1.axvline(0, color='k', lw=0.8, ls=':')
    ax1.axhline(K_MAX, color='g', lw=1, ls='--',
                label=rf'$K_{{\\max}} = {K_MAX:.0f}$ ({20*np.log10(K_MAX):.1f} дБ)')
    ax1.set_xlabel(r'Управляемая расстройка $\\Delta\\varphi$ [мрад]')
    ax1.set_ylabel(r'$K = I_{\\rm on}/I_{\\rm off}$')
    ax1.set_title('(a) Коэффициент подавления — пик')
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # --- Правая панель: I_off/I_on — провал ---
    ax2.plot(dphi * 1e3, I_off, 'b-', lw=2, label='$I_{\\rm off}/I_{\\rm on}$')
    ax2.axvline(0, color='k', lw=0.8, ls=':')
    ax2.axhline(1.0 / K_MAX, color='g', lw=1, ls='--',
                label=rf'$1/K_{{\\max}} = {1.0/K_MAX:.2e}$')
    ax2.set_xlabel(r'Управляемая расстройка $\\Delta\\varphi$ [мрад]')
    ax2.set_ylabel(r'$I_{\\rm off}/I_{\\rm on}$')
    ax2.set_title('(b) Нормированный остаточный ток — провал')
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[OK] Сохранено: {filename}")


# ============================================================
# 5. Количественные метрики
# ============================================================
def null_test_report():
    K0  = K_signal(0.0)
    K1m = K_signal(-1e-3)
    K1p = K_signal(+1e-3)
    dK_dphi_0 = (K_signal(1e-5) - K_signal(-1e-5)) / (2e-5)

    dphi_fine = np.linspace(-5e-3, 5e-3, 200001)
    K_fine = K_signal(dphi_fine)
    mask = K_fine >= K0 / 2.0
    fwhm_num = dphi_fine[mask][-1] - dphi_fine[mask][0] if mask.any() else np.nan

    print("=" * 60)
    print("НУЛЕВОЙ ТЕСТ T3 (Модель B): количественные метрики")
    print("=" * 60)
    print(f"K(0)              = {K0:.1f}  ({20*np.log10(K0):.1f} дБ)")
    print(f"K(±1 мрад)        = {K1m:.1f} / {K1p:.1f}")
    print(f"FWHM (аналит.)    = {FWHM*1e3:.2f} мрад")
    print(f"FWHM (числ.)      = {fwhm_num*1e3:.2f} мрад")
    print(f"dK/dφ при φ=0     = {dK_dphi_0:.2e}  (должно быть ≈0)")
    print()
    print("Сигнатура канала H5:")
    print(f"  [1] Резонансный ПИК K(0) = {K0:.0f} ({20*np.log10(K0):.1f} дБ)")
    print(f"  [2] FWHM ≈ {FWHM*1e3:.2f} мрад")
    print("  [3] Симметрия K(Δφ) = K(−Δφ), dK/dφ|₀ = 0")
    print("  [4] Инверсия фазы остаточного отклика при смене знака Δφ")
    print()
    print("Сигнатура наводки:")
    print("  [1] Нет узкого пика шириной ~6 мрад")
    print("  [2] Нет инверсии знака фазы при Δφ → −Δφ")
    print("  [3] Гладкая зависимость на масштабе ~0.5 рад")
    print("=" * 60)


if __name__ == "__main__":
    null_test_report()
    plot_comparison()