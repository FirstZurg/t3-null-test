"""
Unit-тесты для симуляции нулевого теста T3 (Модель B).

Проверяют:
  1. Пиковое подавление K(0) = 577.4 (55.2 дБ)
  2. Симметрию K(Δφ) = K(−Δφ)
  3. Нулевую производную dK/dφ|_{φ=0} = 0
  4. Полную ширину на полувысоте FWHM = 6.00 мрад
  5. Асимптотическое затухание K(±∞) → 0
  6. Модель B: δφ_err входит в знаменатель
  7. Нормированный остаточный ток I_off/I_on имеет минимум при Δφ = 0
  8. Сигнал vs наводка: сигнал имеет узкий пик, наводка — нет

Запуск:
    pytest test_t3.py -v
"""

import numpy as np
import pytest

from t3_simulation import (
    K_signal,
    K_MAX,
    FWHM,
    DELTA_PHI_ERR,
    DELTA_A,
    EPS_MATCH,
    I_off_norm,
    K_crosstalk,
)


# ============================================================
# 1. Пиковое значение K(0)
# ============================================================
def test_K_at_zero():
    """K(0) = 1/sqrt(3×10⁻⁶) ≈ 577.4"""
    K0 = K_signal(0.0)
    expected = 1.0 / np.sqrt(
        DELTA_PHI_ERR**2 + DELTA_A**2 + EPS_MATCH**2
    )
    assert abs(K0 - expected) < 1e-6
    assert abs(K0 - 577.4) < 0.1, f"K(0) = {K0}, ожидалось ~577.4"
    assert abs(K0 - K_MAX) < 1e-10


def test_K_max_dB():
    """K_MAX в децибелах ≈ 55.2 дБ"""
    dB = 20.0 * np.log10(K_MAX)
    assert abs(dB - 55.2) < 0.1, f"{dB:.2f} дБ, ожидалось ~55.2 дБ"


# ============================================================
# 2. Симметрия K(Δφ) = K(−Δφ)
# ============================================================
@pytest.mark.parametrize("dphi", [1e-4, 5e-4, 1e-3, 2e-3, 3e-3])
def test_symmetry(dphi):
    """K(Δφ) = K(−Δφ) для всех Δφ"""
    assert abs(K_signal(dphi) - K_signal(-dphi)) < 1e-10


# ============================================================
# 3. Производная в нуле
# ============================================================
def test_derivative_at_zero():
    """dK/dφ|_{φ=0} = 0 (пик в нуле, не сдвинут)"""
    eps = 1e-6
    dK = (K_signal(eps) - K_signal(-eps)) / (2.0 * eps)
    assert abs(dK) < 1e-3, f"dK/dφ|₀ = {dK:.2e}, ожидалось ≈0"


# ============================================================
# 4. FWHM
# ============================================================
def test_fwhm_analytic():
    """Аналитический FWHM = 2·sqrt(3)·sqrt(3×10⁻⁶) ≈ 6.00 мрад"""
    assert abs(FWHM - 6.00e-3) < 1e-5, f"FWHM = {FWHM*1e3:.3f} мрад"


def test_fwhm_numeric():
    """Численный FWHM совпадает с аналитическим"""
    dphi = np.linspace(0.0, 5e-3, 200001)
    K = K_signal(dphi)
    half = K_MAX / 2.0
    idx = np.where(K >= half)[0][-1]
    hwhm = dphi[idx]
    fwhm_num = 2.0 * hwhm
    assert abs(fwhm_num - FWHM) < 1e-5, (
        f"Числ. FWHM = {fwhm_num*1e3:.3f} мрад, "
        f"аналит. = {FWHM*1e3:.3f} мрад"
    )


def test_K_at_half_max():
    """K(FWHM/2) = K_MAX/2"""
    dphi_hwhm = FWHM / 2.0
    K_half = K_signal(dphi_hwhm)
    assert abs(K_half - K_MAX / 2.0) < 1e-3


# ============================================================
# 5. Асимптотическое затухание
# ============================================================
def test_asymptotic_decay():
    """K(±∞) → 0"""
    assert K_signal(1.0) < 1.0, "K(1 рад) должно быть < 1"
    assert K_signal(10.0) < 0.1, "K(10 рад) должно быть < 0.1"
    assert K_signal(-10.0) < 0.1, "K(−10 рад) должно быть < 0.1"


def test_K_at_one_mrad():
    """K(±1 мрад) = 500.0 (совпадает со статьёй)"""
    K1 = K_signal(1e-3)
    expected = 1.0 / np.sqrt(
        1e-6 + DELTA_PHI_ERR**2 + DELTA_A**2 + EPS_MATCH**2
    )
    assert abs(K1 - expected) < 1e-6
    assert abs(K1 - 500.0) < 0.1, f"K(1 мрад) = {K1:.2f}, ожидалось 500.0"


# ============================================================
# 6. Модель B: δφ_err входит в знаменатель
# ============================================================
def test_model_B_phi_err_present():
    """При δφ_err → 0 K(0) → 1/sqrt(2×10⁻⁶) ≈ 707.1"""
    K_no_jitter = K_signal(0.0, dphi_err=0.0)
    expected = 1.0 / np.sqrt(DELTA_A**2 + EPS_MATCH**2)
    assert abs(K_no_jitter - expected) < 1e-6
    assert abs(K_no_jitter - 707.1) < 0.1


# ============================================================
# 7. Нормированный остаточный ток I_off/I_on
# ============================================================
def test_I_off_has_minimum_at_zero():
    """I_off/I_on = 1/K имеет минимум при Δφ = 0"""
    I0 = I_off_norm(0.0)
    I1 = I_off_norm(1e-3)
    assert I0 < I1, "Остаточный ток минимален при Δφ = 0"
    assert abs(I0 - 1.0 / K_MAX) < 1e-10


# ============================================================
# 8. Сравнение с наводкой
# ============================================================
def test_signal_vs_crosstalk():
    """Сигнал имеет узкий пик, наводка — нет"""
    dphi = FWHM / 2.0
    K_sig_ratio = K_signal(dphi) / K_signal(0.0)
    K_xt_ratio = K_crosstalk(dphi) / K_crosstalk(0.0)
    assert K_sig_ratio < 0.6, "Сигнал должен упасть вдвое на FWHM/2"
    assert K_xt_ratio > 0.99, "Наводка почти не меняется на FWHM"