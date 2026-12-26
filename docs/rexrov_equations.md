# Equations of the robot

## State: 18 values

```math
\mathbf{x} = \left(\mathbf{C}, \mathbf{v}, \mathbf{p}, \mathbf{b}_\omega, \mathbf{b}_a, \mathbf{b}_{\mathrm{magnetometer}}\right)
```

| Symbol | Meaning | Size | Uncertainty at the start ($`\sigma`$) |
| --- | --- | --- | --- |
| $`\mathbf{C}`$ | rotation from the robot to the world | 3 | $`0.03491`$ (tilt), $`0.1745`$ (yaw) rad |
| $`\mathbf{v}`$ | velocity in the world | 3 | $`0.3`$ m/s |
| $`\mathbf{p}`$ | position in the world | 3 | $`3`$ m |
| $`\mathbf{b}_\omega`$ | bias of the gyro | 3 | $`0.002`$ rad/s |
| $`\mathbf{b}_a`$ | bias of the accelerometer | 3 | $`0.05`$ m/s² |
| $`\mathbf{b}_{\mathrm{magnetometer}}`$ | bias of `/model/rexrov/magnetometer`, learned | 3 | $`0.05`$ |

Positions and velocities are those of `base_link`. Inside, the filter uses the centre of the IMUs instead and measures all mounting positions from there.

The filter works with small errors instead of differences. A turn $`\boldsymbol{\theta}`$ in the world takes the velocity along:

```math
\begin{aligned}
\mathbf{C} &\to \exp\left(\left[\boldsymbol{\theta}\right]_\times\right) \mathbf{C} \\
\mathbf{v} &\to \exp\left(\left[\boldsymbol{\theta}\right]_\times\right) \mathbf{v} + \delta\mathbf{v} \\
\text{everything else: } \mathbf{a} &\to \mathbf{a} + \delta\mathbf{a}
\end{aligned}
```

## Motion: driven by /model/rexrov/imu

With the turn rate $`\boldsymbol{\omega}_m`$ and the acceleration $`\mathbf{a}_m`$ that the IMU measures:

```math
\begin{aligned}
\dot{\mathbf{C}} &= \mathbf{C} \left[\boldsymbol{\omega}_m - \mathbf{b}_\omega\right]_\times \\
\dot{\mathbf{v}} &= \mathbf{C} \left(\mathbf{a}_m - \mathbf{b}_a\right) + \mathbf{g} \\
\dot{\mathbf{p}} &= \mathbf{v}
\end{aligned}
```

Transition of the error over a short time $`\Delta t`$, in the order $`\mathbf{C}, \mathbf{v}, \mathbf{p}, \mathbf{b}_\omega, \mathbf{b}_a`$:

```math
\mathbf{F} \approx \mathbf{I} + \Delta t \begin{pmatrix} \mathbf{0} & \mathbf{0} & \mathbf{0} & -\mathbf{C} & \mathbf{0} \\ \left[\mathbf{g}\right]_\times & \mathbf{0} & \mathbf{0} & -\left[\mathbf{v}\right]_\times \, \mathbf{C} & -\mathbf{C} \\ -\left[\mathbf{v}\right]_\times & \mathbf{I} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{pmatrix}
```

Noise $`\mathbf{Q}`$, as standard deviation after one second:

| Part | $`\sigma`$ |
| --- | --- |
| $`\mathbf{C}`$ | $`0.0002`$ rad |
| $`\mathbf{v}`$ | $`0.0015`$ m/s |
| $`\mathbf{b}_\omega`$ | $`10^{-5}`$ rad/s |
| $`\mathbf{b}_a`$ | $`0.0001`$ m/s² |
| $`\mathbf{b}_{\mathrm{magnetometer}}`$ | $`0.0001`$ |

## DVL: /model/rexrov/dvl/velocity

Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{M}^\top \, \left(\mathbf{C}^\top \, \mathbf{v} + \left[\boldsymbol{\omega}_m - \mathbf{b}_\omega\right]_\times \, \mathbf{r}\right) \\
\mathbf{H}_{\mathbf{C}} &= \mathbf{0} \\
\mathbf{H}_{\mathbf{v}} &= \mathbf{M}^\top \, \mathbf{C}^\top \\
\mathbf{H}_{\mathbf{b}_\omega} &= \mathbf{M}^\top \, \left[\mathbf{r}\right]_\times \\
\mathbf{R} &= 0.02^2 \, \mathbf{I}
\end{aligned}
```

It says nothing about $`\mathbf{C}`$: that block is exactly zero.

| Symbol | Meaning | Value |
| --- | --- | --- |
| $`\mathbf{M}`$ | mounting orientation, as roll, pitch, yaw | 0°, 180°, 0° |
| $`\mathbf{r}`$ | mounting position | (-1.34, 0, -0.75) m |

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## Pressure: /model/rexrov/sea_pressure

Water pressure in pascal, which the filter converts to a height in metres.

```math
\begin{aligned}
h(\mathbf{x}) &= -\mathbf{p}_{z} \\
\mathbf{H}_{\mathbf{p}} &= -\mathbf{e}_z^\top \\
\mathbf{R} &= 0.05099^2
\end{aligned}
```

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## GPS: /model/rexrov/fix

Position of the antenna, in metres in the local world frame.

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{p} + \mathbf{C} \, \mathbf{r} \\
\mathbf{H}_{\mathbf{C}} &= -\left[\mathbf{C} \, \mathbf{r}\right]_\times \\
\mathbf{H}_{\mathbf{p}} &= \mathbf{I} \\
\mathbf{R} &= \operatorname{diag}\left(0.5^2, 0.5^2, 1^2\right)
\end{aligned}
```

| Symbol | Meaning | Value |
| --- | --- | --- |
| $`\mathbf{r}`$ | mounting position | (0, 0, 0.8) m |

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## Magnetometer: /model/rexrov/magnetometer

The magnetic field, from which the filter gets the heading.

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{C}^\top \, \mathbf{m} + \mathbf{b}_{\mathrm{magnetometer}} \\
\mathbf{H}_{\mathbf{C}} &= \mathbf{C}^\top \, \left[\mathbf{m}\right]_\times \\
\mathbf{H}_{\mathbf{b}_{\mathrm{magnetometer}}} &= \mathbf{I} \\
\mathbf{R} &= 0.02^2 \, \mathbf{I}
\end{aligned}
```

| Symbol | Meaning | Value |
| --- | --- | --- |
| $`\mathbf{m}`$ | direction of the earth's field: east, north, up | (0.3605, 0.01428, 0.9326) |

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## Correction

For each measurement $`\mathbf{z}`$, with its $`h`$, $`\mathbf{H}`$ and $`\mathbf{R}`$ from above:

```math
\begin{aligned}
\mathbf{K} &= \mathbf{P} \mathbf{H}^\top \left(\mathbf{H} \mathbf{P} \mathbf{H}^\top + \mathbf{R}\right)^{-1} \\
\mathbf{x} &\leftarrow \mathbf{x} \boxplus \mathbf{K} \left(\mathbf{z} - h(\mathbf{x})\right) \\
\mathbf{P} &\leftarrow \left(\mathbf{I} - \mathbf{K} \mathbf{H}\right) \mathbf{P}
\end{aligned}
```

Here $`\boxplus`$ applies the errors as defined at the top. The UKF uses $`h`$ directly and needs no $`\mathbf{H}`$.
