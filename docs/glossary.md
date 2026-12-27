# Glossary

The [symbols](#symbols) in the formulas and the [terms](#terms) in the README and the code. The
formulas themselves are in [rexrov_equations.md](rexrov_equations.md), and `robot.explain()` writes
them for your own robot.

## Symbols

Bold capitals are matrices, bold small letters are vectors. Some browsers do not show the bold on
GitHub. *Plain text* is what `print(robot.explain())` shows in a terminal. In the code, `x` is a
`State` and `e` an `Estimate`.

### State

| Symbol | Plain text | Meaning | Unit | Code |
|---|---|---|---|---|
| $\mathbf{x}$ | `x` | state: all that the filter estimates | | `State` |
| $\mathbf{C}$ | `C` | rotation from the robot to the world. Often called R elsewhere | | `x.rotation` |
| $\mathbf{v}$ | `v` | velocity of `base_link` in the world | m/s | `x.velocity` |
| $\mathbf{p}$ | `p` | position of `base_link` in the world | m | `x.position` |
| $\mathbf{b}_\omega$ | `b_ω` | bias of the gyro, only with an IMU | rad/s | `x["gyro_bias"]` |
| $\mathbf{b}_a$ | `b_a` | bias of the accelerometer, only with an IMU | m/s² | `x["accel_bias"]` |
| $\mathbf{s}_\omega$ | `s_ω` | scale error of the gyro, one for each axis, if switched on | | `x["gyro_scale"]` |
| $\mathbf{s}_a$ | `s_a` | scale error of the accelerometer, one for each axis, if switched on | | `x["accel_scale"]` |
| $\boldsymbol{\theta}_\omega$ | `θ_ω` | how far the gyro is turned against the accelerometer, if switched on | rad | `x["gyro_tilt"]` |
| $\boldsymbol{\omega}$ | `ω` | turn rate in the robot frame, part of the state only without an IMU | rad/s | `x["angular_velocity"]` |
| $\psi$ | `ψ` | yaw, computed from $\mathbf{C}$ | rad | `x.yaw` |

Sensors can bring errors of their own into the state, see `Vector`. Their index is the end of the topic, for
example of `/mag`, `/heading`, `/fix` and `/odom`:

| Symbol | Plain text | Meaning | Unit | Code |
|---|---|---|---|---|
| $\mathbf{b}_{\mathrm{mag}}$ | `b_mag` | bias of a magnetometer | fraction of the earth's field | `x["/mag bias"]` |
| $b_{\mathrm{heading}}$ | `b_heading` | bias of a compass | rad | `x["/heading bias"]` |
| $\mathbf{b}_{\mathrm{dvl}}$ | `b_dvl` | bias of a DVL | m/s | `x["/dvl bias"]` |
| $\mathrm{tilt}_{\mathrm{dvl}}$ | `tilt_dvl` | how far a DVL is turned from its `rpy_deg`, as a small turn in its own axes | rad | `x["/dvl tilt"]` |
| $\mathrm{offset}_{\mathrm{fix}}$ | `offset_fix` | offset of a GPS: east, north, up | m | `x["/fix offset"]` |
| $\mathrm{scale}_{\mathrm{odom}}$ | `scale_odom` | scale error of wheels or a DVL. 0.05 means that it shows 5 percent too much | | `x["/odom scale"]` |

### Errors and uncertainty

| Symbol | Plain text | Meaning | Unit | Code |
|---|---|---|---|---|
| $\boldsymbol{\theta}$ | `θ` | error of $\mathbf{C}$, as a small turn in the world frame | rad | `d[:3]` in `x.plus(d)` |
| $\delta\mathbf{v}$, $\delta\mathbf{a}$ | `δv`, `δa` | error of the velocity, and of any other part $\mathbf{a}$ of the state | | `d[3:]` in `x.plus(d)` |
| $\mathbf{P}$ | `P` | covariance of the errors of the state | | `e.P` |
| $\sigma$ | `σ` | standard deviation | | names with `_std`, and `noise` |

### Motion

| Symbol | Plain text | Meaning | Unit | Code |
|---|---|---|---|---|
| $\boldsymbol{\omega}_m$ | `ω_m` | turn rate that the IMU measures | rad/s | `x.gyro` |
| $\mathbf{a}_m$ | `a_m` | acceleration that the IMU measures. At rest it shows 9.81 upwards | m/s² | `StrapdownMotion.accel` |
| $\mathbf{g}$ | `g` | gravity, (0, 0, -9.81) | m/s² | `GRAVITY` |
| $\Delta t$ | `Δt` | a short time, usually from one IMU reading to the next | s | `dt` |
| $\dot{\mathbf{p}}$ | `dp/dt` | a dot means change per second | | |
| $\mathbf{F}$ | `F` | transition: what the errors become after $\Delta t$ | | `motion.jacobian(x)` |
| | `A` | the blocks of $\mathbf{F} \approx \mathbf{I} + \mathbf{A} \Delta t$ | | `error_dynamics` |
| $\mathbf{Q}$ | `Q` | covariance that is added in each prediction | | `Q` |

### Measurement

| Symbol | Plain text | Meaning | Unit | Code |
|---|---|---|---|---|
| $\mathbf{z}$ | `z` | what a sensor has measured | | `z` |
| $h(\mathbf{x})$ | `h(x)` | what it should measure in state $\mathbf{x}$, without noise | | `sensor.expected(x)` |
| $\mathbf{H}$ | `H` | Jacobian of *h*: how it changes with the errors of the state | | `sensor.jacobian(x)` |
| $\mathbf{H}_{\mathbf{v}}$ | `H[v]` | the columns of $\mathbf{H}$ for one part of the state, here the velocity | | `H[:, x.layout["velocity"]]` |
| $\mathbf{R}$ | `R` | covariance of the measurement noise. Not a rotation | | `sensor.R`, or from the message |
| $\mathbf{r}$ | `r` | mounting position relative to `base_link` | m | `at` |
| $\mathbf{M}$ | `M` | mounting orientation: rotation from the sensor to the robot | | `rpy_deg`, inside `R_mount` |
| $\mathbf{m}$ | `m` | direction of the earth's magnetic field: east, north, up. Its length is 1 | | `Magnetometer.field` |
| $\mathbf{d}$ | `d` | shorthand for a vector whose length a sensor measures, for example from a beacon to the robot | | |
| $\frac{\partial \psi}{\partial \boldsymbol{\theta}}$ | `∂ψ/∂θ` | how yaw changes with a small turn. About (0, 0, 1) if the robot is level | | |

### Correction

| Symbol | Plain text | Meaning | Code |
|---|---|---|---|
| $\mathbf{z} - h(\mathbf{x})$ | `z - h(x)` | how far the measurement is from what was expected, in textbooks the *innovation* | `z - expected.z` |
| $\mathbf{H} \mathbf{P} \mathbf{H}^\top + \mathbf{R}$ | `H P Hᵀ + R` | covariance of that difference, in textbooks **S** | `S` |
| $\mathbf{P}_{zz}$, $\mathbf{P}_{xz}$ | | covariance of $h(\mathbf{x})$, and between the state and it. In an EKF $\mathbf{H} \mathbf{P} \mathbf{H}^\top$ and $\mathbf{P} \mathbf{H}^\top$ | `P_zz`, `P_xz` in `Expected` |
| $\mathbf{K}$ | `K` | Kalman gain: how much of the difference goes into the state | `K` in `Filter.correct` |
| $\leftarrow$ | `←` | the new value on the left comes from the old ones on the right | |

### Notation

| Symbol | Plain text | Meaning | Code |
|---|---|---|---|
| $\boxplus$ | `⊞` | adds a small error to a state, with turns treated as turns | `x.plus(d)` |
| $\boxminus$ | | the reverse: the difference of two states as a small error. Not in the formulas, but in the paper by Hertzberg et al. | `x.minus(other)` |
| $\left[\mathbf{r}\right]_\times$ | `[r]×` | matrix for the cross product: $\left[\mathbf{r}\right]_\times \mathbf{a} = \mathbf{r} \times \mathbf{a}$ | `skew(r)` |
| $\exp\left(\left[\boldsymbol{\theta}\right]_\times\right)$ | `exp([θ]×)` | rotation matrix for a turn around $\boldsymbol{\theta}$ by its length | `so3_exp(theta)` |
| $\mathbf{C}^\top$ | `Cᵀ` | transpose. For a rotation this is the reverse turn, here from the world to the robot | `C.T` |
| $\mathbf{I}$, $\mathbf{0}$ | `I`, `0` | identity matrix, and all zeros | |
| $\mathbf{e}_x$, $\mathbf{e}_y$, $\mathbf{e}_z$ | `e_x`, `e_y`, `e_z` | unit vectors along the axes | |
| $\mathbf{p}_z$, $\left(\mathbf{C}^\top\right)_x$ | `p_z`, `(Cᵀ)_x` | one value of a vector, one row of a matrix | `p[2]`, `C.T[0]` |
| $\mathrm{diag}(\ldots)$ | `diag(...)` | matrix with these values on the diagonal and zeros elsewhere | `np.diag` |
| $\left\lVert \mathbf{d} \right\rVert$ | `‖d‖` | length of a vector | `np.linalg.norm(d)` |
| $\odot$, $\oslash$ | `⊙`, `⊘` | multiply or divide value by value | `a * b`, `a / b` |
| $\mathbf{a}^{\circ 2}$ | `a^∘2` | power of each value | `a**2` |

### Easy to mix up

- $\mathbf{C}$ is a rotation, $\mathbf{R}$ is noise. Many books use R for both.
- $\mathbf{p}$ is a position, $\mathbf{P}$ is a covariance.
- $\mathbf{m}$ is the magnetic field, $\mathbf{M}$ is a mounting orientation, m is metres.
- $\boldsymbol{\omega}$ is estimated, $\boldsymbol{\omega}_m$ is measured and still has its bias.
- `x.velocity` and `x.position` are those of `base_link`. `x["velocity"]` and `x["position"]` are
  those of the point the filter uses inside, see *origin*. $\mathbf{P}$ belongs to that point too.

## Terms

| Term | Meaning |
|---|---|
| **Accelerometer** | Part of an IMU. Measures acceleration minus gravity, so it shows 9.81 m/s² upwards at rest. |
| **AHRS** | Attitude and heading reference system, a device that gives a finished orientation. |
| **Alike** | Column of `track.diagnosis()`: how much each error of a sensor is like the one before. 0 is pure noise, 1 an error that stays. |
| **AUV** | Autonomous underwater vehicle. |
| **base_link** | The zero point of the robot. Mounting positions and results refer to it. |
| **Bias** | An error that is added to every reading and changes slowly or not at all. The filter always estimates that of gyro and accelerometer, and that of a magnetometer, compass or DVL if you switch it on. |
| **Coasting** | Without an IMU: the robot is assumed to keep its speed and turn rate between messages. `Coasting` says how well that holds. |
| **Compass** | Here a device that gives a finished heading. See *magnetometer*. |
| **Consistency** | Squared real error compared with the uncertainty the filter states. 1 is ideal, above 1 means too confident. In the literature NEES, here divided by the number of values. |
| **Correction** | The step in which a measurement changes the state, in textbooks also *update*. |
| **Covariance** | Matrix that says how large errors are and how they go together. On its diagonal are the squared standard deviations. |
| **Declination** | Angle between magnetic and true north. `Magnetometer` needs no extra value for it, because `field` is given as east, north and up. |
| **Drift** | An error that grows with time because small errors add up, for example in the position without GPS. |
| **DVL** | Doppler velocity log. Measures the velocity over the sea floor with sound. |
| **EKF** | Extended Kalman filter. Replaces the functions by straight lines at the current state, with their Jacobians. |
| **Error** | Column of `track.diagnosis()`: size of the errors compared with the stated uncertainty. 1 is ideal. |
| **Estimate** | State and covariance at one time. |
| **Fading error** | An error that comes and goes, such as the offset of a GPS. It is always about equally large, but after `lasts` seconds only a third of the old one is left. In the literature a first-order Gauss-Markov process. |
| **Fix** | One position from a GPS. |
| **Flat ground** | Knowledge that the ground is roughly level, so roll and pitch are about zero. |
| **GNSS, GPS** | Satellite positioning. GPS is the American system and here the name for all of them. |
| **Gyro** | Gyroscope, part of an IMU. Measures the turn rate. |
| **Heading** | Direction the robot points to, here the same as *yaw*: counted from **east**, positive to the left. A nautical compass counts from north, to the right. |
| **IMU** | Inertial measurement unit: gyro and accelerometer in one device. |
| **Jacobian** | Matrix of derivatives: how the results of a function change with each of its inputs. |
| **Kalman filter** | Alternates between *prediction* and *correction* and weighs both by their uncertainty. |
| **Knowledge** | A measurement without a device, applied again and again, for example that the robot does not slip sideways. In the literature a pseudo-measurement. |
| **Late message** | A message that arrives after others with a later time. Up to `max_delay` seconds late it is inserted where it belongs. |
| **Learned error** | An error of a sensor that is part of the state, so the filter estimates it along the way. The sensor brings it as a `Vector`. |
| **Lever arm** | Distance between a sensor and the point of interest. When the robot turns, a sensor away from the centre moves, and the filter takes that into account. |
| **Local frame** | East, north and up in metres around a zero point on the earth. `LocalFrame` converts latitude and longitude (WGS84) to it. |
| **Localization** | Finding out where the robot is and which way it points. |
| **Magnetometer** | Measures the magnetic field as a vector. The filter gets the heading from it. |
| **Manifold** | A curved space that looks flat close up, such as that of all orientations. It is why states need ⊞ and ⊟ instead of + and -. |
| **Message** | One reading of a sensor, with the time of the measurement. |
| **Mounting position, orientation** | Where a sensor sits on the robot (`at`) and how it is turned (`rpy_deg`). |
| **NCLT** | Dataset of the University of Michigan, recorded with a Segway. The test on a real robot. |
| **No side slip** | Knowledge that a point of the robot, usually the rear axle, moves neither sideways nor up. In the literature a nonholonomic constraint. |
| **Noise** | Error that is new in every reading and averages out. In the code its standard deviation. |
| **Noise density** | Noise of an IMU per square root of hertz, as in datasheets. Times the square root of the rate it gives the noise of one reading. |
| **Offset** | Learned error that is added to a reading, for example the metres by which a GPS is off for a while. |
| **Origin** | The point of the robot the filter uses inside. With IMUs their weighted centre, otherwise `base_link`. |
| **Outlier** | A single reading that is far off. Left out if it is as unlikely as 4.5 standard deviations. |
| **Particle** | One of many guesses about the state. Here each one is a small EKF. In the literature a Rao-Blackwellized particle filter, or a mixture of Kalman filters. |
| **Patience** | Seconds a sensor may disagree before it is either ignored or followed. |
| **POSIM** | Underwater simulator for ROS 2 and Gazebo, successor of the UUV Simulator. |
| **Prediction** | The step from one time to the next, with the IMU or by coasting. The uncertainty grows. |
| **Random walk** | An error that takes a small random step all the time. It grows with the square root of time, so it is given per square root of second. |
| **RexROV** | The simulated underwater vehicle in the examples. |
| **RMS** | Root mean square: the root of the mean of the squared errors. Large errors count more than in a plain mean. |
| **Robot frame** | x forward, y left, z up, with `base_link` as zero point. Also *body frame*. |
| **Roll, pitch, yaw** | Turns around x, y and z of the robot. Positive roll leans to the right, positive pitch points the nose **down**, positive yaw turns to the left. |
| **RTK GPS** | GPS that is accurate to centimetres with the help of a base station. |
| **Scale error** | An error that grows with the reading, for example from a wrong wheel radius or speed of sound. |
| **Sensor frame** | The axes of the sensor itself. |
| **Standard deviation** | Usual size of an error, *σ*. About two thirds of the errors of a value are smaller. |
| **Start** | Where the robot begins and how sure that is. |
| **State** | All that the filter estimates: orientation, velocity and position, and what sensors and motion bring along, such as biases or the turn rate. |
| **Strapdown** | The IMU is fixed to the robot and turns with it, so its readings are turned into the world by computation. |
| **TF** | The part of ROS that knows how the frames of a robot lie to each other. `at="tf"` takes mounting positions from it. |
| **Tilt** | Roll and pitch together: how far the robot is from level. As an option of a DVL: how far the device is turned from where `rpy_deg` says. |
| **Topic** | Name under which a sensor sends its messages, such as `/imu`. |
| **Track** | The estimates of a whole run. |
| **Turn rate** | How fast the robot turns, in rad/s. Also *angular velocity*. |
| **UKF** | Unscented Kalman filter. Sends a set of sample states through the functions, so it needs no Jacobians. |
| **Virtual IMU** | The average of several IMUs. The filter sees only this one. |
| **Weighted centre** | Mean position of the IMUs. Those with less noise count more. |
| **World frame** | x east, y north, z up. |
| **Yaw** | See *heading*. |
