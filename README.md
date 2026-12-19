# T3 Null Test Simulation

Simulation of the **T3 null test** for the "frame compensation" channel (Channel III)
in the rotated-frame geometrodynamics model on $\mathcal{M}_4 = S^3 \times S^1_{R_{\rm comp}}$.

The code computes the current-suppression factor $K(\Delta\varphi) \equiv I_{\rm on}/I_{\rm off}$
as a function of the controlled phase detuning $\Delta\varphi$, and compares the
expected signal (a narrow Lorentzian peak at $\Delta\varphi = 0$) with a parasitic
electromagnetic crosstalk (a smooth, monotonic background).

## Physical background

In the T3 protocol, a receiving loop is placed inside a solid copper shield
(attenuation $\gtrsim 10^{40}$ at $50\ {\rm MHz}$). A counter-phase frame modulation
is tuned to cancel the induced EMF. The residual current is

$$
K(\Delta\varphi) = \frac{1}{\sqrt{\Delta\varphi^2 + \delta\varphi_{\rm err}^2
+ (\Delta A/A)^2 + \varepsilon_{\rm match}^2}},
$$

where:

| Symbol | Meaning | Default |
|---|---|---|
| $\Delta\varphi$ | controlled phase detuning (rad) | variable |
| $\delta\varphi_{\rm err}$ | hardware phase jitter of the DDS (rad) | $10^{-3}$ |
| $\Delta A/A$ | relative amplitude mismatch | $10^{-3}$ |
| $\varepsilon_{\rm match}$ | frame-coupling mismatch | $10^{-3}$ |

At $\Delta\varphi = 0$ the peak suppression is $K(0) \approx 577$ ($55.2\ {\rm dB}$),
with FWHM $\approx 6.0\ {\rm mrad}$. The normalized residual current
$I_{\rm off}/I_{\rm on} = 1/K$ has a **dip** at $\Delta\varphi = 0$.

## Installation

```bash
pip install numpy matplotlib pytest
