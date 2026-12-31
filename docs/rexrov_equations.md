# Equations of the robot

## State: 18 values

```math
\mathbf{x} = \left(\mathbf{C}_{wb}, \mathbf{v}_w, \mathbf{p}_w, \mathbf{b}_\omega, \mathbf{b}_a, \mathbf{b}_{\mathrm{magnetometer}}\right)
```

| Symbol | Meaning | Size | Uncertainty at the start ($`\sigma`$) |
| --- | --- | --- | --- |
| $`\mathbf{C}_{wb}`$ | rotation from the robot to the world | 3 | $`0.03491`$ (tilt), $`0.1745`$ (yaw) rad |
| $`\mathbf{v}_w`$ | velocity in the world | 3 | $`0.3`$ m/s |
| $`\mathbf{p}_w`$ | position in the world | 3 | $`3`$ m |
| $`\mathbf{b}_\omega`$ | bias of the gyro | 3 | $`0.002`$ rad/s |
| $`\mathbf{b}_a`$ | bias of the accelerometer | 3 | $`0.05`$ m/s² |
| $`\mathbf{b}_{\mathrm{magnetometer}}`$ | bias of `/model/rexrov/magnetometer` | 3 | $`0.05`$ |

The end of an index says in which axes a vector is given: $`w`$ for the world (east, north, up), $`b`$ for the robot (forward, left, up), $`s`$ for the sensor. $`\mathbf{C}_{wb}`$ turns from $`b`$ to $`w`$, and its transpose from $`w`$ to $`b`$.

Positions and velocities are those of `base_link`. Inside, the filter uses the centre of the IMUs instead and measures all mounting positions from there.

The filter works with small errors instead of differences. A turn $`\boldsymbol{\theta}_w`$ takes the velocity along:

```math
\begin{aligned}
\mathbf{C}_{wb} &\to \exp\left(\left[\boldsymbol{\theta}_w\right]_\times\right) \mathbf{C}_{wb} \\
\mathbf{v}_w &\to \exp\left(\left[\boldsymbol{\theta}_w\right]_\times\right) \left(\mathbf{v}_w + \delta\mathbf{v}_w\right) \\
\text{everything else: } \mathbf{a} &\to \mathbf{a} + \delta\mathbf{a}
\end{aligned}
```

## Motion: driven by /model/rexrov/imu

With the turn rate $`\boldsymbol{\omega}_{m,b}`$ and the acceleration $`\mathbf{a}_{m,b}`$ that the IMU measures, in the axes of the robot:

```math
\begin{aligned}
\dot{\mathbf{C}}_{wb} &= \mathbf{C}_{wb} \left[\boldsymbol{\omega}_{m,b} - \mathbf{b}_\omega\right]_\times \\
\dot{\mathbf{v}}_w &= \mathbf{C}_{wb} \left(\mathbf{a}_{m,b} - \mathbf{b}_a\right) + \mathbf{g}_w \\
\dot{\mathbf{p}}_w &= \mathbf{v}_w
\end{aligned}
```

Transition of the error over a short time $`\Delta t`$, in the order $`\mathbf{C}_{wb}, \mathbf{v}_w, \mathbf{p}_w, \mathbf{b}_\omega, \mathbf{b}_a`$:

```math
\mathbf{F} \approx \mathbf{I} + \Delta t \begin{pmatrix} \mathbf{0} & \mathbf{0} & \mathbf{0} & -\mathbf{C}_{wb} & \mathbf{0} \\ \left[\mathbf{g}_w\right]_\times & \mathbf{0} & \mathbf{0} & -\left[\mathbf{v}_w\right]_\times \, \mathbf{C}_{wb} & -\mathbf{C}_{wb} \\ -\left[\mathbf{v}_w\right]_\times & \mathbf{I} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{pmatrix}
```

Noise $`\mathbf{Q}`$, as standard deviation after one second:

| Part | $`\sigma`$ |
| --- | --- |
| $`\mathbf{C}_{wb}`$ | $`0.0002`$ rad |
| $`\mathbf{v}_w`$ | $`0.0015`$ m/s |
| $`\mathbf{b}_\omega`$ | $`10^{-5}`$ rad/s |
| $`\mathbf{b}_a`$ | $`0.0001`$ m/s² |
| $`\mathbf{b}_{\mathrm{magnetometer}}`$ | $`0.0001`$ |

## DVL: /model/rexrov/dvl/velocity

Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{C}_{bs}^\top \, \left(\mathbf{C}_{wb}^\top \, \mathbf{v}_w + \left[\boldsymbol{\omega}_{m,b} - \mathbf{b}_\omega\right]_\times \, \mathbf{r}_b\right) \\
\mathbf{H}_{\mathbf{C}_{wb}} &= \mathbf{0} \\
\mathbf{H}_{\mathbf{v}_w} &= \mathbf{C}_{bs}^\top \, \mathbf{C}_{wb}^\top \\
\mathbf{H}_{\mathbf{b}_\omega} &= \mathbf{C}_{bs}^\top \, \left[\mathbf{r}_b\right]_\times \\
\mathbf{R} &= 0.02^2 \, \mathbf{I}
\end{aligned}
```

It says nothing about $`\mathbf{C}_{wb}`$: that block is exactly zero.

| Symbol | Meaning | Value |
| --- | --- | --- |
| $`\mathbf{C}_{bs}`$ | mounting orientation, as roll, pitch, yaw | 0°, 180°, 0° |
| $`\mathbf{r}_b`$ | mounting position | (-1.34, 0, -0.75) m |

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## Pressure: /model/rexrov/sea_pressure

Water pressure in pascal, which the filter converts to a height in metres.

```math
\begin{aligned}
h(\mathbf{x}) &= -\mathbf{p}_{w,z} \\
\mathbf{H}_{\mathbf{p}_w} &= -\mathbf{e}_z^\top \\
\mathbf{R} &= 0.05099^2
\end{aligned}
```

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## GPS: /model/rexrov/fix

Position of the antenna, in metres in the local world frame.

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{p}_w + \mathbf{C}_{wb} \, \mathbf{r}_b \\
\mathbf{H}_{\mathbf{C}_{wb}} &= -\left[\mathbf{C}_{wb} \, \mathbf{r}_b\right]_\times \\
\mathbf{H}_{\mathbf{p}_w} &= \mathbf{I} \\
\mathbf{R} &= \operatorname{diag}\left(0.5^2, 0.5^2, 1^2\right)
\end{aligned}
```

| Symbol | Meaning | Value |
| --- | --- | --- |
| $`\mathbf{r}_b`$ | mounting position | (0, 0, 0.8) m |

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## Magnetometer: /model/rexrov/magnetometer

The magnetic field, from which the filter gets the heading.

```math
\begin{aligned}
h(\mathbf{x}) &= \mathbf{C}_{wb}^\top \, \mathbf{m}_w + \mathbf{b}_{\mathrm{magnetometer}} \\
\mathbf{H}_{\mathbf{C}_{wb}} &= \mathbf{C}_{wb}^\top \, \left[\mathbf{m}_w\right]_\times \\
\mathbf{H}_{\mathbf{b}_{\mathrm{magnetometer}}} &= \mathbf{I} \\
\mathbf{R} &= 0.02^2 \, \mathbf{I}
\end{aligned}
```

| Symbol | Meaning | Value |
| --- | --- | --- |
| $`\mathbf{m}_w`$ | direction of the earth's field: east, north, up | (0.3605, 0.01428, 0.9326) |

If the message brings a covariance, it takes the place of $`\mathbf{R}`$.

## Correction

For each measurement $`\mathbf{z}`$, with its $`h`$, $`\mathbf{H}`$ and $`\mathbf{R}`$ from above:

```math
\begin{aligned}
\mathbf{K} &= \mathbf{P}_{xx} \mathbf{H}^\top \left(\mathbf{H} \mathbf{P}_{xx} \mathbf{H}^\top + \mathbf{R}\right)^{-1} \\
\mathbf{x} &\leftarrow \mathbf{x} \boxplus \mathbf{K} \left(\mathbf{z} - h(\mathbf{x})\right) \\
\mathbf{P}_{xx} &\leftarrow \left(\mathbf{I} - \mathbf{K} \mathbf{H}\right) \mathbf{P}_{xx}
\end{aligned}
```

Here $`\boxplus`$ applies the errors as defined at the top. The UKF uses $`h`$ directly and needs no $`\mathbf{H}`$.
